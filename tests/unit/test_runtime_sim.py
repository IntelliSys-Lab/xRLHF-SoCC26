"""Router + client against fake vLLM servers (asyncio only, no Ray / GPU).

VERL is stubbed when it is not installed, so this runs on a laptop. Each fake server
"decodes" one token per tick and honours ``abort_all_requests(abort_only=True)`` by returning
the tokens generated so far with stop_reason "aborted", like VERL's vLLM server.
"""

import asyncio
import importlib
import sys
import types
from dataclasses import dataclass, field
from typing import Any, Optional

import pytest


def _install_verl_stub():
    try:
        importlib.import_module("verl.workers.rollout.llm_server")
        return
    except Exception:
        pass

    @dataclass
    class TokenOutput:
        token_ids: list
        log_probs: Optional[list] = None
        routed_experts: Any = None
        stop_reason: Optional[str] = None
        num_preempted: Optional[int] = None
        extra_fields: dict = field(default_factory=dict)

    class LLMServerClient:
        def __init__(self, config, load_balancer_handle=None, **kwargs):
            self.config = config
            self._load_balancer = load_balancer_handle

    mods = {
        "verl": types.ModuleType("verl"),
        "verl.utils": types.ModuleType("verl.utils"),
        "verl.workers": types.ModuleType("verl.workers"),
        "verl.workers.rollout": types.ModuleType("verl.workers.rollout"),
        "verl.workers.rollout.llm_server": types.ModuleType("verl.workers.rollout.llm_server"),
        "verl.workers.rollout.replica": types.ModuleType("verl.workers.rollout.replica"),
    }
    mods["verl.utils"].normalize_token_ids = lambda ids: list(ids)
    mods["verl.workers.rollout.llm_server"].LLMServerClient = LLMServerClient
    mods["verl.workers.rollout.replica"].TokenOutput = TokenOutput
    sys.modules.update(mods)


_install_verl_stub()

from verl.workers.rollout.replica import TokenOutput  # noqa: E402

from xrlhf.runtime.client import XRLHFClient  # noqa: E402
from xrlhf.runtime.context import RequestContext, reset_request, set_request  # noqa: E402
from xrlhf.runtime.router import XRLHFRouter  # noqa: E402


class Remote:
    """Gives an object Ray-like ``handle.method.remote(...)`` calls that return awaitables."""

    def __init__(self, obj):
        self._obj = obj

    def __getattr__(self, name):
        attr = getattr(self._obj, name)

        class _Method:
            @staticmethod
            def remote(*args, **kwargs):
                result = attr(*args, **kwargs)
                if asyncio.iscoroutine(result):
                    return asyncio.ensure_future(result)
                fut = asyncio.get_running_loop().create_future()
                fut.set_result(result)
                return fut

        return _Method


class FakeServer:
    def __init__(self, name, tick, true_len):
        self.name = name
        self.tick = tick
        self.true_len = true_len  # session id -> total response length
        self.abort_epoch = 0
        self.served = []

    async def generate(self, request_id, prompt_ids, sampling_params, session_id, **kwargs):
        # a resumed request arrives as the original prompt + the tokens generated so far
        done_before = len(prompt_ids) - PROMPT_LEN
        target = self.true_len[session_id]
        budget = sampling_params.get("max_tokens", 10**9)
        epoch = self.abort_epoch
        out = []
        self.served.append(session_id)
        while done_before + len(out) < target and len(out) < budget:
            await asyncio.sleep(self.tick)
            if self.abort_epoch != epoch:
                return TokenOutput(token_ids=out, log_probs=[0.0] * len(out), stop_reason="aborted", extra_fields={"global_steps": 1})
            out.append(done_before + len(out))
        reason = "completed" if done_before + len(out) >= target else "length"
        return TokenOutput(token_ids=out, log_probs=[0.0] * len(out), stop_reason=reason, extra_fields={"global_steps": 1, "num_cached_tokens": 0})

    async def abort_all_requests(self, abort_only=False, **kwargs):
        self.abort_epoch += 1
        return {"aborted_count": -1}


PROMPT_LEN = 5


@dataclass
class Cfg:
    @dataclass
    class _A:
        @dataclass
        class _R:
            response_length: int = 10_000

        rollout: Any = field(default_factory=_R)

    actor_rollout_ref: Any = field(default_factory=_A)


def build(true_len, cut=False, tau=0.5, ticks=None):
    ticks = ticks or {"colo": 0.001, "a1": 0.001, "a2": 0.001}
    servers = {name: FakeServer(name, ticks[name], true_len) for name in ticks}
    actors = [
        {"actor_id": "colo", "gpus": 2, "colocated": True, "capacity": 64},
        {"actor_id": "a1", "gpus": 2, "capacity": 64},
        {"actor_id": "a2", "gpus": 2, "capacity": 64},
    ]
    router = XRLHFRouter({k: Remote(v) for k, v in servers.items()}, actors, cut_migrate=cut, cut_threshold=tau)
    client = XRLHFClient(config=Cfg(), load_balancer_handle=Remote(router))
    return servers, router, client


async def run_requests(client, uids, n):
    async def one(uid, k):
        token = set_request(RequestContext(uid, k))
        try:
            return (uid, k), await client.generate(f"req-{uid}-{k}", prompt_ids=[0] * PROMPT_LEN, sampling_params={})
        finally:
            reset_request(token)

    return dict(await asyncio.gather(*[one(u, k) for u in uids for k in range(n)]))


def test_assignment_waits_for_readiness_and_completes():
    async def main():
        true_len = {f"u{i}:{k}": 20 + 5 * i for i in range(6) for k in range(2)}
        servers, router, client = build(true_len)
        assignment = {"u0": "colo", "u1": "colo", "u2": "a1", "u3": "a1", "u4": "a2", "u5": "a2"}
        plan = {"actors": ["colo", "a1", "a2"], "assignment": assignment, "expected_requests": {"colo": 4, "a1": 4, "a2": 4}, "total_requests": 12}
        await router.begin_step(1, plan, ready=["colo"])
        task = asyncio.ensure_future(run_requests(client, list(assignment), 2))
        await asyncio.sleep(0.05)
        # standalone actors are not ready: nothing was sent to them yet
        assert servers["a1"].served == [] and servers["a2"].served == []
        assert len(servers["colo"].served) == 4
        await router.mark_ready(["a1", "a2"])
        results = await task
        assert await router.wait_step_done(5.0)
        for (uid, k), out in results.items():
            assert out.token_ids == list(range(true_len[f"{uid}:{k}"]))
        summary = router.step_summary()
        assert all(summary["actors"][a]["t_done"] is not None for a in ("colo", "a1", "a2"))
        assert sorted(summary["lengths"]["u5"]) == [45, 45]
        return summary

    asyncio.run(main())


def test_cut_and_migrate_preserves_every_token():
    async def main():
        # a1 has one straggler per prompt; colo is fast and idle after its short share
        true_len = {}
        for i in range(4):
            for k in range(2):
                true_len[f"u{i}:{k}"] = 10
        true_len["u2:1"] = 400
        true_len["u3:1"] = 400
        servers, router, client = build(true_len, cut=True, tau=0.5, ticks={"colo": 0.001, "a1": 0.002, "a2": 0.001})
        assignment = {"u0": "colo", "u1": "colo", "u2": "a1", "u3": "a1"}
        plan = {"actors": ["colo", "a1"], "assignment": assignment, "expected_requests": {"colo": 4, "a1": 4}, "total_requests": 8}
        await router.begin_step(1, plan, ready=["colo", "a1"])
        results = await run_requests(client, list(assignment), 2)
        assert await router.wait_step_done(5.0)
        for (uid, k), out in results.items():
            assert out.token_ids == list(range(true_len[f"{uid}:{k}"])), (uid, k)
            assert out.stop_reason == "completed"
        summary = router.step_summary()
        kinds = [e[1] for e in summary["events"]]
        assert "cut" in kinds
        assert summary["actors"]["a1"]["migrated_out"] == 2
        assert summary["actors"]["colo"]["migrated_in"] == 2
        # a1 is released long before the stragglers finish on colo
        assert summary["actors"]["a1"]["t_done"] < summary["actors"]["colo"]["t_done"]
        assert sorted(summary["lengths"]["u2"]) == [10, 400]

    asyncio.run(main())


def test_no_cuts_on_time_balanced_steps():
    async def main():
        true_len = {f"u{i}:{k}": 10 for i in range(4) for k in range(2)}
        true_len["u2:1"] = 400
        true_len["u3:1"] = 400
        servers, router, client = build(true_len, cut=True, tau=0.5, ticks={"colo": 0.001, "a1": 0.002, "a2": 0.001})
        assignment = {"u0": "colo", "u1": "colo", "u2": "a1", "u3": "a1"}
        plan = {"actors": ["colo", "a1"], "assignment": assignment, "expected_requests": {"colo": 4, "a1": 4},
                "total_requests": 8, "chosen": {"split": "time"}}
        await router.begin_step(1, plan, ready=["colo", "a1"])
        await run_requests(client, list(assignment), 2)
        assert await router.wait_step_done(5.0)
        summary = router.step_summary()
        assert "cut" not in [e[1] for e in summary["events"]]
        assert summary["actors"]["a1"]["migrated_out"] == 0

    asyncio.run(main())


def test_budget_exhausted_during_abort_is_not_retried():
    async def main():
        true_len = {"u0:0": 50}
        servers, router, client = build(true_len)
        plan = {"actors": ["colo"], "assignment": {"u0": "colo"}, "expected_requests": {"colo": 1}, "total_requests": 1}
        await router.begin_step(1, plan, ready=["colo"])
        token = set_request(RequestContext("u0", 0))
        try:
            out = await client.generate("r", prompt_ids=[0] * PROMPT_LEN, sampling_params={"max_tokens": 20})
        finally:
            reset_request(token)
        assert out.stop_reason == "length" and len(out.token_ids) == 20
        assert await router.wait_step_done(1.0)

    asyncio.run(main())


@pytest.mark.parametrize("ready_first", [True, False])
def test_spread_mode_without_plan(ready_first):
    async def main():
        true_len = {f"u{i}:{k}": 8 for i in range(5) for k in range(3)}
        servers, router, client = build(true_len)
        plan = {"actors": ["colo", "a1"], "assignment": None, "expected_requests": {}, "total_requests": 15}
        await router.begin_step(1, plan, ready=["colo", "a1"] if ready_first else ["colo"])
        task = asyncio.ensure_future(run_requests(client, [f"u{i}" for i in range(5)], 3))
        if not ready_first:
            await asyncio.sleep(0.02)
            await router.mark_ready(["a1"])
        await task
        assert await router.wait_step_done(2.0)
        assert servers["a2"].served == []
        assert servers["a1"].served and servers["colo"].served

    asyncio.run(main())
