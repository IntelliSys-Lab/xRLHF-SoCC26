"""Per-step routing state of the xRLHF router (pure Python).

``runtime/router.py`` wraps this in a Ray actor and adds the waiting for readiness and the
calls to the servers. Keeping the bookkeeping here makes it testable without Ray.

Modes:
* assignment: each prompt uid has a planned actor (the xrlhf system);
* spread: least-loaded over the step's actors (the verl system);
* validate: least-loaded over the validation actors, no completion tracking.

An actor is *done* when it has finished its share of the step; standalone actors are
released then. With cut-and-migrate on, a standalone actor that has completed ``cut_threshold``
of its share hands its unfinished requests to the co-located actor once that one has finished
its own share and has free slots (``check_cuts``).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from xrlhf.scheduler.types import ActorSpec


@dataclass
class ActorRun:
    actor_id: str
    colocated: bool
    capacity: int
    selected: bool = False
    ready: bool = False
    done: bool = False
    expected: int = 0
    completed: int = 0
    inflight: dict[str, str] = field(default_factory=dict)  # request id -> uid (routed, not finished)
    routed: set[str] = field(default_factory=set)  # request ids ever routed here this step
    incoming: int = 0  # slots reserved for migrated requests that have not arrived yet
    cutting: bool = False
    share_finished: bool = False  # finished its planned share once this step (stays set)
    migrated_out: int = 0
    migrated_in: int = 0
    response_tokens: int = 0
    t_ready: float | None = None
    t_first_start: float | None = None
    t_done: float | None = None

    @property
    def remaining(self) -> int:
        return max(0, self.expected - self.completed)

    @property
    def free_slots(self) -> int:
        return self.capacity - len(self.inflight) - self.incoming

    def summary(self) -> dict[str, Any]:
        return {
            "actor_id": self.actor_id,
            "colocated": self.colocated,
            "selected": self.selected,
            "expected": self.expected,
            "completed": self.completed,
            "migrated_out": self.migrated_out,
            "migrated_in": self.migrated_in,
            "response_tokens": self.response_tokens,
            "t_ready": self.t_ready,
            "t_first_start": self.t_first_start,
            "t_done": self.t_done,
        }


@dataclass
class Migration:
    source: str
    moves: dict[str, str]  # request id -> destination actor


class RouterState:
    def __init__(
        self,
        actors: Sequence[ActorSpec],
        cut_migrate: bool = False,
        cut_threshold: float = 0.7,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.specs = {a.actor_id: a for a in actors}
        self.cut_migrate = cut_migrate
        self.cut_threshold = cut_threshold
        self.clock = clock
        self.mode = "idle"
        self.step = -1
        self.cuts_allowed = True
        self.assignment_mode = False
        self.runs: dict[str, ActorRun] = {}
        self.uid_map: dict[str, str] = {}
        self.redirect: dict[str, str] = {}
        # request id -> source actor of a planned move, until the move is counted (abort record or
        # re-route, whichever comes first) or undone (the request finished on its source)
        self.moved_from: dict[str, str] = {}
        self.total_requests = 0
        self.routed_ids: set[str] = set()
        self.finished_ids: set[str] = set()
        self.lengths: dict[str, list[int]] = {}
        self.t_begin: float | None = None
        self._new_done: list[str] = []
        self._fresh_runs(selected=list(self.specs), ready=list(self.specs))

    # ------------------------------------------------------------------ setup
    def _fresh_runs(self, selected: Iterable[str], ready: Iterable[str]) -> None:
        selected, ready = set(selected), set(ready)
        self.runs = {
            aid: ActorRun(aid, spec.colocated, spec.capacity, selected=aid in selected, ready=aid in ready)
            for aid, spec in self.specs.items()
        }

    def add_actor(self, actor: ActorSpec) -> None:
        self.specs[actor.actor_id] = actor
        self.runs.setdefault(actor.actor_id, ActorRun(actor.actor_id, actor.colocated, actor.capacity))

    def begin_step(
        self,
        step: int,
        actors: Sequence[str],
        assignment: dict[str, str] | None,
        expected: dict[str, int] | None,
        total_requests: int,
        ready: Iterable[str] = (),
        allow_cuts: bool = True,
    ) -> list[str]:
        """Start a training step; returns actors that are done from the start (no share).

        Args:
            allow_cuts: cut-and-migrate may run this step (when ``cut_migrate`` is on).
        """
        unknown = set(actors) - set(self.specs)
        if unknown:
            raise KeyError(f"unknown actors in plan: {sorted(unknown)}")
        self.mode = "train"
        self.step = step
        self.cuts_allowed = allow_cuts
        self.t_begin = self.clock()
        self._fresh_runs(selected=actors, ready=[])
        self.uid_map = dict(assignment or {})
        self.assignment_mode = assignment is not None
        self.redirect = {}
        self.moved_from = {}
        self.total_requests = total_requests
        self.routed_ids = set()
        self.finished_ids = set()
        self.lengths = {}
        self._new_done = []
        for aid in actors:
            self.runs[aid].expected = (expected or {}).get(aid, 0)
        for aid in ready:
            self.mark_ready(aid)
        if self.assignment_mode:
            for aid in actors:
                self._maybe_done(self.runs[aid])
        return self.pop_done()

    def begin_validation(self, actors: Sequence[str]) -> None:
        self.mode = "validate"
        self._fresh_runs(selected=actors, ready=actors)
        self.uid_map = {}
        self.redirect = {}
        self.moved_from = {}
        self.assignment_mode = False

    def mark_ready(self, actor_id: str) -> None:
        run = self.runs[actor_id]
        if not run.ready:
            run.ready = True
            run.t_ready = self.clock()

    # ------------------------------------------------------------------ routing
    def _least_loaded(self, candidates: list[ActorRun]) -> ActorRun:
        return min(candidates, key=lambda r: ((len(r.inflight) + r.incoming) / max(r.capacity, 1), not r.colocated, r.actor_id))

    def choose(self, uid: str | None, request_id: str) -> str:
        """Pick the actor for a request and register it there.

        The returned actor may not be ready yet; the caller waits for it. A request that
        comes back after an abort keeps its actor unless it was migrated.
        """
        if request_id in self.redirect:
            dest = self.runs[self.redirect.pop(request_id)]
            dest.incoming -= 1
            dest.migrated_in += 1
            # the client may re-send before the source's abort is recorded
            self._count_move_out(request_id)
            return self._register(dest, uid, request_id)
        for run in self.runs.values():
            if request_id in run.inflight:
                return run.actor_id
        if self.mode == "train":
            target = self.uid_map.get(uid) if uid is not None else None
            if target is not None and not self.runs[target].done:
                return self._register(self.runs[target], uid, request_id)
            candidates = [r for r in self.runs.values() if r.selected and not r.done]
            if not candidates:
                # late request after every actor finished: reopen the co-located actor
                candidates = [r for r in self.runs.values() if r.colocated] or list(self.runs.values())
                for r in candidates:
                    r.done = False
            run = self._least_loaded(candidates)
            if self.assignment_mode:
                run.expected += 1
            return self._register(run, uid, request_id)
        candidates = [r for r in self.runs.values() if r.selected] or list(self.runs.values())
        return self._register(self._least_loaded(candidates), uid, request_id)

    def _register(self, run: ActorRun, uid: str | None, request_id: str) -> str:
        run.inflight[request_id] = uid or ""
        run.routed.add(request_id)
        before = len(self.routed_ids)
        self.routed_ids.add(request_id)
        if self.mode == "train" and not self.assignment_mode and before < self.total_requests <= len(self.routed_ids):
            # the batch is fully routed: idle actors are done now
            for other in self.runs.values():
                self._maybe_done(other)
        return run.actor_id

    def on_start(self, actor_id: str) -> None:
        run = self.runs[actor_id]
        if run.t_first_start is None:
            run.t_first_start = self.clock()

    def finish(
        self,
        actor_id: str,
        request_id: str,
        uid: str | None,
        aborted: bool,
        response_len: int = 0,
    ) -> list[str]:
        """Record a returned request; returns actors that became done."""
        run = self.runs[actor_id]
        run.inflight.pop(request_id, None)
        if aborted:
            self._count_move_out(request_id)
        else:
            run.completed += 1
            run.response_tokens += response_len
            self.finished_ids.add(request_id)
            if uid is not None and self.mode == "train":
                self.lengths.setdefault(uid, []).append(response_len)
            dest_id = self.redirect.pop(request_id, None)
            self.moved_from.pop(request_id, None)
            if dest_id is not None:
                # finished on the source before the abort reached it: undo the move
                dest = self.runs[dest_id]
                dest.incoming -= 1
                dest.expected -= 1
                run.expected += 1
                self._maybe_done(dest)
        self._maybe_done(run)
        return self.pop_done()

    def _count_move_out(self, request_id: str) -> None:
        src_id = self.moved_from.pop(request_id, None)
        if src_id is not None:
            self.runs[src_id].migrated_out += 1

    def _maybe_done(self, run: ActorRun) -> None:
        if self.mode != "train" or run.done or not run.selected:
            return
        if run.inflight or run.incoming:
            return
        if self.assignment_mode:
            finished = run.completed >= run.expected
        else:
            # without a plan an actor is done once the whole batch has been routed and its own
            # requests have returned
            finished = len(self.routed_ids) >= self.total_requests
        if finished:
            run.done = True
            run.share_finished = True
            run.t_done = self.clock()
            self._new_done.append(run.actor_id)

    def pop_done(self) -> list[str]:
        out, self._new_done = self._new_done, []
        return out

    @property
    def step_done(self) -> bool:
        return self.mode == "train" and all(r.done for r in self.runs.values() if r.selected)

    # ------------------------------------------------------------------ cut-and-migrate
    def check_cuts(self) -> list[Migration]:
        if not (self.cut_migrate and self.cuts_allowed and self.mode == "train" and self.assignment_mode):
            return []
        migrations = []
        sources = sorted(
            (r for r in self.runs.values() if r.selected and not r.done and not r.cutting and not r.colocated and r.ready),
            key=lambda r: -len(r.inflight),
        )
        for src in sources:
            pending = list(src.inflight)
            if not pending or src.expected <= 0:
                continue
            if len(src.routed) < src.expected:  # some of its share has not arrived yet
                continue
            if src.completed < self.cut_threshold * src.expected:
                continue
            # Only the co-located actor, and only once its own share is finished, takes the tail:
            # its GPUs are the learner's and stay allocated, so moving work there releases the
            # source for free. A busy destination would decode its own (heaviest) share more
            # slowly; another standalone actor would only be kept instead of the source.
            dests = sorted(
                (
                    r
                    for r in self.runs.values()
                    if r is not src
                    and r.selected
                    and r.ready
                    and r.colocated
                    and r.share_finished
                    and not r.cutting
                    and r.free_slots > 0
                ),
                key=lambda r: (-r.free_slots, r.actor_id),
            )
            if sum(r.free_slots for r in dests) < len(pending):
                continue
            moves: dict[str, str] = {}
            queue = iter(pending)
            for dest in dests:
                for _ in range(dest.free_slots):
                    rid = next(queue, None)
                    if rid is None:
                        break
                    moves[rid] = dest.actor_id
                    dest.incoming += 1
                    dest.expected += 1
                    src.expected -= 1
                    if dest.done:  # the co-located actor takes work again
                        dest.done = False
                        dest.t_done = None
                if len(moves) == len(pending):
                    break
            src.cutting = True
            self.redirect.update(moves)
            self.moved_from.update({rid: src.actor_id for rid in moves})
            migrations.append(Migration(src.actor_id, moves))
        return migrations

    # ------------------------------------------------------------------ reporting
    def summary(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "mode": self.mode,
            "t_begin": self.t_begin,
            "total_requests": self.total_requests,
            "finished": len(self.finished_ids),
            "actors": {aid: run.summary() for aid, run in self.runs.items()},
        }
