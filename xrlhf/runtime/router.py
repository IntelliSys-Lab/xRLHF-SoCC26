"""The xRLHF router: a Ray actor that sends each request to its planned rollout actor.

It holds requests for an actor until the trainer marks that actor ready (weights synced),
tracks completions to find when each actor has finished its share (release), and performs
cut-and-migrate. Bookkeeping lives in ``xrlhf.scheduler.routing.RouterState``.

It also implements VERL's load-balancer protocol (``acquire_server`` / ``release_server`` /
``add_servers`` ...), so VERL code that talks to "the load balancer" keeps working. Create it
with a high ``max_concurrency``: every in-flight request may be parked in ``acquire``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any

from xrlhf.scheduler.routing import RouterState
from xrlhf.scheduler.types import ActorSpec

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class XRLHFRouter:
    def __init__(
        self,
        servers: dict[str, Any],
        actors: list[dict[str, Any]],
        cut_migrate: bool = False,
        cut_threshold: float = 0.7,
    ):
        self.servers = dict(servers)
        specs = [ActorSpec(**a) for a in actors]
        self.state = RouterState(specs, cut_migrate=cut_migrate, cut_threshold=cut_threshold, clock=time.time)
        self.ready: dict[str, asyncio.Event] = {}
        self.step_done = asyncio.Event()
        self.events: list[tuple[float, str, str, Any]] = []
        self._reset_ready(ready=list(self.servers))

    # ------------------------------------------------------------------ lifecycle (driver)
    def _reset_ready(self, ready: list[str]) -> None:
        self.ready = {aid: asyncio.Event() for aid in self.servers}
        for aid in ready:
            self.ready[aid].set()

    def _log(self, kind: str, actor: str, data: Any = None) -> None:
        self.events.append((time.time(), kind, actor, data))

    async def begin_step(self, step: int, plan: dict[str, Any], ready: list[str]) -> list[str]:
        self.events = []
        self.step_done = asyncio.Event()
        self._reset_ready(ready=[])
        # Time-balanced groups end together by design: cutting there would move the standalone
        # actors' tails onto the co-located actor once its small share is done.
        allow_cuts = plan.get("chosen", {}).get("split", "count") != "time"
        done = self.state.begin_step(
            step,
            plan["actors"],
            plan.get("assignment"),
            plan.get("expected_requests"),
            plan["total_requests"],
            allow_cuts=allow_cuts,
        )
        self._mark_ready(ready)
        for aid in done:
            self._log("done", aid)
        self._log("begin", "", {"step": step, "actors": plan["actors"], "cuts": allow_cuts})
        return done

    async def mark_ready(self, actor_ids: list[str]) -> None:
        self._mark_ready(actor_ids)

    def _mark_ready(self, actor_ids: list[str]) -> None:
        for aid in actor_ids:
            self.state.mark_ready(aid)
            self.ready[aid].set()
            self._log("ready", aid)
        self._check_cuts()

    async def begin_validation(self, actor_ids: list[str]) -> None:
        self.state.begin_validation(actor_ids)
        self._reset_ready(ready=actor_ids)

    async def wait_step_done(self, timeout: float = 30.0) -> bool:
        if self.state.mode != "train":
            return True
        if self.state.step_done:
            return True
        try:
            await asyncio.wait_for(self.step_done.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    def step_summary(self) -> dict[str, Any]:
        out = self.state.summary()
        out["lengths"] = self.state.lengths
        out["events"] = self.events
        return out

    # ------------------------------------------------------------------ requests (clients)
    async def acquire(self, route_id: str, uid: str | None = None) -> tuple[str, Any]:
        actor = self.state.choose(uid, route_id)
        event = self.ready.get(actor)
        if event is not None and not event.is_set():
            await event.wait()
        self.state.on_start(actor)
        return actor, self.servers[actor]

    async def release(
        self,
        actor: str,
        route_id: str,
        uid: str | None = None,
        aborted: bool = False,
        response_len: int = 0,
        failed: bool = False,
    ) -> None:
        if failed:
            self._log("failed", actor, route_id)
        done = self.state.finish(actor, route_id, uid, aborted, response_len)
        for aid in done:
            self._log("done", aid)
        if self.state.step_done:
            self.step_done.set()
        self._check_cuts()

    def _check_cuts(self) -> None:
        for migration in self.state.check_cuts():
            self._log("cut", migration.source, dict(migration.moves))
            server = self.servers[migration.source]
            # every unfinished request of the source is being moved, so abort them all; admission
            # stays open and the prefix cache is kept
            asyncio.get_running_loop().create_task(self._abort(server, migration.source))

    async def _abort(self, server: Any, actor: str) -> None:
        try:
            result = await server.abort_all_requests.remote(abort_only=True)
            self._log("aborted", actor, result.get("aborted_count") if isinstance(result, dict) else result)
        except Exception as exc:  # the requests then finish on the source; the move is undone
            logger.warning("abort on %s failed: %s", actor, exc)

    # ------------------------------------------------------------------ VERL load-balancer protocol
    async def acquire_server(self, request_id: str, **extra) -> tuple[str, Any]:
        return await self.acquire(str(request_id))

    async def release_server(self, server_id: str, request_id: str | None = None) -> None:
        if request_id is not None:
            await self.release(server_id, str(request_id))

    def require_acquire_fields(self) -> list[str]:
        return []

    def require_release_fields(self) -> list[str]:
        return ["request_id"]

    def add_servers(self, servers: dict[str, Any]) -> None:
        for sid, handle in servers.items():
            self.servers[sid] = handle
            self.ready.setdefault(sid, asyncio.Event())
            self.state.add_actor(ActorSpec(sid, gpus=1))

    def remove_servers(self, server_ids: list[str]) -> None:
        for sid in server_ids:
            self.servers.pop(sid, None)

    def get_all_servers(self) -> list[str]:
        return list(self.servers)

    def clear_sticky_cache(self) -> dict:
        return {"cleared_entries": 0, "server_loads": self._loads()}

    def _loads(self) -> dict[str, int]:
        return {aid: len(run.inflight) for aid, run in self.state.runs.items()}

    def get_status(self) -> dict:
        loads = self._loads()
        return {"servers": loads, "total_inflight": sum(loads.values()), "active_servers": len(loads)}

    def get_total_inflight(self) -> int:
        return sum(self._loads().values())
