"""Step planner: length prediction, actor scaling, prompt assignment and placement.

``StepPlanner.plan`` turns one step's prompt batch into a ``StepPlan``; ``observe`` feeds the
step's real response lengths back (predictor update, decode-speed calibration, and the paper's
static-replay fallback for actor scaling).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from xrlhf.scheduler.config import XRLHFConfig
from xrlhf.scheduler.placement import order_actors
from xrlhf.scheduler.predictor import LengthPredictor
from xrlhf.scheduler.profile import PerfProfile
from xrlhf.scheduler.scaling import PlanOptions, estimate_plan, score_plans
from xrlhf.scheduler.types import ActorSpec, PlanEstimate, PromptSpec, StepPlan

# The time-balanced cut is scored once this share of a batch's prompts has its own length
# history: first-epoch predictions (from the reference answers) are too rough to balance on.
_TIME_SPLIT_MIN_HISTORY = 0.5


def profile_from_config(config: XRLHFConfig) -> PerfProfile:
    return PerfProfile.load(config.profile_path) if config.profile_path else PerfProfile()


@dataclass
class _PlanContext:
    step: int
    prompts: list[PromptSpec]
    ordered: list[ActorSpec]
    candidates: list[tuple[int, str]]  # (actor count, split)
    splits: list[str]  # cuts scored this step
    options: PlanOptions
    chosen_n: int
    chosen_split: str
    groups: list[list[int]]  # prompt indices per actor, as executed
    static_n: int
    scaled: bool


class StepPlanner:
    def __init__(self, config: XRLHFConfig, actors: Sequence[ActorSpec], profile: PerfProfile, default_len: float):
        if not actors:
            raise ValueError("no rollout actors")
        self.config = config
        self.actors = list(actors)
        self.profile = profile
        self.predictor = LengthPredictor(window=config.ewma_window, default_len=default_len)
        self._force_static = False
        self._last: _PlanContext | None = None

    # ------------------------------------------------------------------ planning
    def _bounds(self) -> tuple[int, int, int]:
        n_total = len(self.actors)
        n_min = min(self.config.min_actors, n_total)
        n_max = min(self.config.max_actors, n_total)
        static_n = max(n_min, min(self.config.static_num_actors, n_max))
        return n_min, n_max, static_n

    def _estimate(
        self,
        prompts: Sequence[PromptSpec],
        ordered: Sequence[ActorSpec],
        n: int,
        options: PlanOptions,
        lengths: dict[str, Sequence[float]] | None = None,
        split: str = "count",
        groups: Sequence[Sequence[int]] | None = None,
    ) -> tuple[PlanEstimate, list[tuple[ActorSpec, list[int]]]]:
        return estimate_plan(prompts, ordered, n, self.profile, dataclasses.replace(options, split=split), lengths, groups)

    def plan(
        self, step: int, prompts: list[PromptSpec], synced: Sequence[str] = (), sync_group: Sequence[str] | None = None
    ) -> StepPlan:
        """Plan one step.

        Args:
            synced: standalone actors that already hold the step's weights (after the warm-up
                sync or a validation on every actor); they are planned with no sync.
            sync_group: the standalone actors of the previous weight sync, if known; a plan that
                syncs another set is charged the setup of a new transfer group.
        """
        if not prompts:
            raise ValueError("empty prompt batch")
        cfg = self.config
        assign = cfg.is_xrlhf
        self.predictor.predict(prompts)
        history = sum(p.key in self.predictor for p in prompts) / len(prompts)
        splits = ["count", "time"] if assign and history >= _TIME_SPLIT_MIN_HISTORY else ["count"]
        ordered = order_actors(self.actors, self.profile)
        n_min, n_max, static_n = self._bounds()
        options = PlanOptions(
            prompt_assignment=assign,
            synced=frozenset(synced),
            sync_group=None if sync_group is None else frozenset(sync_group),
        )

        scaled = assign and not self._force_static
        reason = "scaled" if scaled else ("static (fallback)" if self._force_static else "static")
        self._force_static = False
        counts = list(range(n_min, n_max + 1)) if scaled else [static_n]
        candidates = [(n, s) for n in counts for s in (splits if n > 1 else ["count"])]

        estimates = {(n, s): self._estimate(prompts, ordered, n, options, split=s) for n, s in candidates}
        chosen = score_plans([e for e, _ in estimates.values()], cfg.time_weight)
        if scaled and not chosen.feasible:
            # no candidate satisfies the overlap condition: use the static count
            reason = "static (no feasible plan)"
            statics = [(static_n, s) for s in (splits if static_n > 1 else ["count"])]
            for key in statics:
                if key not in estimates:
                    estimates[key] = self._estimate(prompts, ordered, static_n, options, split=key[1])
            chosen = score_plans([estimates[k][0] for k in statics], cfg.time_weight)
        pairs = estimates[(chosen.num_actors, chosen.split)][1]

        assignment = None
        expected: dict[str, int] = {}
        if assign:
            assignment = {}
            for actor, group in pairs:
                expected[actor.actor_id] = sum(prompts[i].n for i in group)
                for i in group:
                    assignment[prompts[i].uid] = actor.actor_id

        self._last = _PlanContext(
            step=step,
            prompts=prompts,
            ordered=ordered,
            candidates=candidates,
            splits=splits,
            options=options,
            chosen_n=chosen.num_actors,
            chosen_split=chosen.split,
            groups=[list(group) for _, group in pairs],
            static_n=static_n,
            scaled=scaled,
        )
        return StepPlan(
            step=step,
            actors=[actor.actor_id for actor, _ in pairs],
            assignment=assignment,
            expected_requests=expected,
            total_requests=sum(p.n for p in prompts),
            chosen={**chosen.summary(), "actors": [a.to_dict() for a in chosen.actors]},
            candidates=[e.summary() for e, _ in estimates.values()],
            reason=reason,
        )

    # ------------------------------------------------------------------ feedback
    def observe(
        self, step: int, lengths_by_uid: dict[str, Sequence[int]], actor_busy_s: dict[str, float] | None = None
    ) -> dict[str, Any]:
        """Update the predictor with a step's real lengths, calibrate the decode speed and run
        the static replay.

        Args:
            actor_busy_s: actor id -> seconds from its first request to its last completion.
        """
        ctx = self._last
        if ctx is None or ctx.step != step:
            return {}
        by_key: dict[str, list[int]] = {}
        predicted: dict[str, float] = {}
        ref_lens: dict[str, int | None] = {}
        for prompt in ctx.prompts:
            got = lengths_by_uid.get(prompt.uid)
            if got:
                by_key.setdefault(prompt.key, []).extend(int(x) for x in got)
                predicted[prompt.key] = prompt.predicted_len
                ref_lens[prompt.key] = prompt.ref_len
        metrics: dict[str, Any] = self.predictor.observe(by_key, predicted, ref_lens).to_dict()

        # the chosen plan re-estimated on the real lengths, against the measured busy times
        actual = self._estimate(
            ctx.prompts, ctx.ordered, ctx.chosen_n, ctx.options, lengths_by_uid, ctx.chosen_split, ctx.groups
        )[0]
        if actor_busy_s:
            scale = self.profile.decode_scale
            measured = modelled = 0.0
            for est in actual.actors:
                busy = actor_busy_s.get(est.actor_id, 0.0)
                work = (est.t_decode + est.t_prefill) / scale
                if busy > 0 and work > 0:
                    measured += busy
                    modelled += work
            metrics["xrlhf/profile/decode_scale"] = self.profile.calibrate(measured, modelled)

        if ctx.scaled and len({n for n, _ in ctx.candidates}) > 1:
            # Judge the plans by time and cost on the real lengths, without the overlap
            # condition (it filters plans before a step).
            chosen_key = (ctx.chosen_n, ctx.chosen_split)
            statics = [(ctx.static_n, s) for s in (ctx.splits if ctx.static_n > 1 else ["count"])]
            outcome = dataclasses.replace(ctx.options, overlap_slack=None)
            replay = {}
            for n, s in dict.fromkeys([*ctx.candidates, *statics]):
                groups = ctx.groups if (n, s) == chosen_key else None
                replay[(n, s)] = self._estimate(ctx.prompts, ctx.ordered, n, outcome, lengths_by_uid, s, groups)[0]
            score_plans(list(replay.values()), self.config.time_weight)
            chosen_score = replay[chosen_key].score
            static_scores = [replay[k].score for k in statics if replay[k].score is not None]
            static_score = min(static_scores) if static_scores else None
            worse = static_score is not None and (chosen_score is None or chosen_score > static_score + 1e-9)
            self._force_static = worse
            metrics["xrlhf/replay/fallback_next"] = float(worse)
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {
            "predictor": self.predictor.state_dict(),
            "force_static": self._force_static,
            "decode_scale": self.profile.decode_scale,
            "regroup_s": self.profile.regroup_s,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.predictor.load_state_dict(state.get("predictor", {}))
        self._force_static = bool(state.get("force_static", False))
        if "decode_scale" in state:
            self.profile.decode_scale = float(state["decode_scale"])
        if "regroup_s" in state:
            self.profile.regroup_s = float(state["regroup_s"])
