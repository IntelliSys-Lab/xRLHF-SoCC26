"""XRLHFTrainer: VERL's synchronous PPO trainer plus the xRLHF actor pool.

Layout: the learner's GPUs host VERL's hybrid rollout replica (the *co-located* actor);
``rollout.nnodes`` x ``rollout.n_gpus_per_node`` more GPUs host standalone replicas (the
*standalone* actors). One ``XRLHFRouter`` serves both.

Per training step (hook order of VERL v0.10.0's v1 trainer):

1. ``_submit_batch_to_rollout`` (inside ``prepare_step``): plan the step (lengths, actor
   count, assignment, placement), start it in the router, then hand the batch to VERL.
2. ``on_sample_begin``: sync weights to the selected standalone actors only and mark them
   ready, so their parked requests start. The xrlhf system also holds the co-located actor
   until the sync has ended; the verl system lets it decode meanwhile, as VERL does.
3. The router releases each actor when its share is done (and may cut and migrate).
4. ``on_sample_end``: feed the real lengths back to the planner.
5. ``on_step_end``: VERL updates the co-located actor's weights; the ledger closes the step
   and its metrics are logged with the step.
"""

from __future__ import annotations

import json
import logging
import os
import time
from copy import deepcopy
from dataclasses import asdict
from typing import Any
from uuid import uuid4

import ray
import torch
from omegaconf import OmegaConf
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.rollout.llm_server import LLMServerManager

from xrlhf.accounting import StepLedger, TraceWriter
from xrlhf.runtime import weights as sync_weights
from xrlhf.runtime.client import XRLHFClient
from xrlhf.runtime.router import XRLHFRouter
from xrlhf.runtime.sync import TimedCheckpointEngineManager
from xrlhf.scheduler.config import XRLHFConfig
from xrlhf.scheduler.placement import sync_targets
from xrlhf.scheduler.planner import StepPlanner, profile_from_config
from xrlhf.scheduler.types import ActorSpec, PromptSpec, StepPlan

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

SCHEDULER_STATE_FILE = "xrlhf_scheduler.json"

# a transfer phase this much longer than VERL's own sync timer had a new transfer group to set up
_MIN_REGROUP_S = 0.6


def _node_of(handle: Any) -> str:
    try:
        from ray.util.state import get_actor

        info = get_actor(handle._actor_id.hex())
        return getattr(info, "node_id", "") or ""
    except Exception:
        return ""


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, torch.Tensor) or hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


class XRLHFTrainer(PPOTrainerSync):
    # ------------------------------------------------------------------ setup
    def _setup(self):
        self.xcfg = XRLHFConfig.from_dict(OmegaConf.to_container(self.config.xrlhf, resolve=True))
        self._pending_scheduler_state = None
        if self.xcfg.is_xrlhf:
            self._configure_sync_backend()
        super()._setup()
        rollout_cfg = self.config.actor_rollout_ref.rollout

        # standalone actors on their own GPUs
        self.standalone_server_manager = None
        self.standalone_checkpoint_manager = None
        if rollout_cfg.nnodes > 0:
            standalone_config = deepcopy(self.config)
            standalone_rollout = standalone_config.actor_rollout_ref.rollout
            memory = standalone_rollout.get("standalone_gpu_memory_utilization")
            if memory is not None:
                standalone_rollout.gpu_memory_utilization = memory
            if self.xcfg.is_xrlhf:
                # VERL frees a standalone engine's KV cache around every sync (an engine sleep and
                # wake) only for replicas with free_cache_engine set. The prefix cache is still
                # reset after every sync.
                standalone_rollout.free_cache_engine = False
            self.standalone_server_manager = LLMServerManager.create(
                config=standalone_config, start_rank=len(self.llm_server_manager.rollout_replicas)
            )
            self.standalone_checkpoint_manager = TimedCheckpointEngineManager(
                config=omega_conf_to_dataclass(rollout_cfg.checkpoint_engine), actor_wg=self.actor_rollout_wg, replicas=[]
            )

        # actor registry: actor id = the replica's server address (VERL's server id)
        self.actor_specs: dict[str, ActorSpec] = {}
        self.actor_replicas: dict[str, Any] = {}
        servers: dict[str, Any] = {}
        capacity = int(rollout_cfg.max_num_seqs)
        groups = [(self.llm_server_manager, True)]
        if self.standalone_server_manager is not None:
            groups.append((self.standalone_server_manager, False))
        for manager, colocated in groups:
            for replica in manager.rollout_replicas:
                for address, handle in replica.get_request_server_endpoints():
                    self.actor_specs[address] = ActorSpec(
                        actor_id=address,
                        gpus=int(replica.world_size),
                        node_id=_node_of(handle),
                        colocated=colocated,
                        rank=int(replica.replica_rank),
                        capacity=capacity,
                    )
                    self.actor_replicas[address] = replica
                    servers[address] = handle
        self.colocated_ids = [a for a, s in self.actor_specs.items() if s.colocated]
        self.standalone_ids = [a for a, s in self.actor_specs.items() if not s.colocated]
        logger.info("xRLHF actors (%s): %s", self.xcfg.system, {a: asdict(s) for a, s in self.actor_specs.items()})

        self.router = (
            ray.remote(XRLHFRouter)
            .options(name=f"xrlhf_router_{uuid4().hex[:8]}", max_concurrency=100000, num_cpus=1)
            .remote(
                servers=servers,
                actors=[asdict(s) for s in self.actor_specs.values()],
                cut_migrate=self.xcfg.is_xrlhf,
                cut_threshold=self.xcfg.cut_threshold,
            )
        )

        self.profile = profile_from_config(self.xcfg)
        self.planner = StepPlanner(
            self.xcfg, list(self.actor_specs.values()), self.profile, default_len=rollout_cfg.response_length / 2
        )
        if self._pending_scheduler_state is not None:
            self.planner.load_state_dict(self._pending_scheduler_state)
        self.learner_gpus = int(self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes)
        self.trace = TraceWriter(self.xcfg.trace_dir)
        self.actor_version: dict[str, int | None] = {a: None for a in self.standalone_ids}
        self._weights_version: int | None = None
        self._held: list[str] = []  # co-located actors waiting for the step's weight sync
        self._sync_group: frozenset[str] | None = None  # the standalone actors of the last weight sync
        self._plan: StepPlan | None = None
        self._ledger: StepLedger | None = None
        self._xmetrics: dict[str, Any] = {}
        self._record: dict[str, Any] = {}
        self._t: dict[str, float] = {}

    def _configure_sync_backend(self) -> None:
        """Send the weights in the engines' dtype (``xrlhf/runtime/weights.py``).

        The learner's ranks and the manager build the engine by name, after importing
        ``custom_backend_module``. The vLLM servers switch on vLLM's weight transfer from a table
        of VERL's own backend names, or from ``engine_kwargs`` for a name they do not know.
        """
        rollout = self.config.actor_rollout_ref.rollout
        if rollout.checkpoint_engine.backend != sync_weights.BACKEND:
            raise ValueError(f"the xrlhf system syncs with {sync_weights.BACKEND} (set by python -m xrlhf.train)")
        OmegaConf.update(rollout, "checkpoint_engine.custom_backend_module", sync_weights.__name__, force_add=True)
        OmegaConf.update(
            rollout, "engine_kwargs.vllm.weight_transfer_config.backend", sync_weights.VLLM_BACKEND, force_add=True
        )
        engines = str(rollout.get("dtype") or "bfloat16")
        if isinstance(getattr(torch, engines, None), torch.dtype):
            OmegaConf.update(
                rollout, f"checkpoint_engine.engine_kwargs.{sync_weights.BACKEND}.rollout_dtype", engines, force_add=True
            )

    def get_llm_client(self):
        return XRLHFClient(config=self.config, load_balancer_handle=self.router)

    def _rollout_server_managers(self) -> list:
        managers = super()._rollout_server_managers()
        if getattr(self, "standalone_server_manager", None) is not None:
            managers.append(self.standalone_server_manager)
        return managers

    # ------------------------------------------------------------------ weights
    def _sync_standalone(self, actor_ids: list[str], learn_regroup: bool = True) -> float:
        """Bring the given standalone actors to the current weights; returns seconds spent."""
        current = [a for a in self.standalone_ids if self.actor_version.get(a) == self._weights_version]
        stale = sync_targets(actor_ids, self.standalone_ids, current)
        if not stale or self.standalone_checkpoint_manager is None:
            return 0.0
        start = time.time()
        manager = self.standalone_checkpoint_manager
        manager.replicas = [self.actor_replicas[a] for a in stale]
        result = manager.update_weights(self._weights_version)
        manager.wait_for_weight_update()
        elapsed = time.time() - start
        transfer = manager.pop_phases(elapsed)["transfer"]
        engine_s = float(result.get("checkpoint_engine/sync_time_s") or 0.0) if isinstance(result, dict) else 0.0
        # VERL's own timer starts once the transfer group exists; what the transfer phase has on
        # top of it is the setup of a new group, paid when the targets differ from the last sync's
        setup = transfer - engine_s if engine_s > 0 and transfer - engine_s >= _MIN_REGROUP_S else 0.0
        if setup and learn_regroup:
            self.profile.observe_regroup(setup)
        self._sync_group = frozenset(stale)
        steady = elapsed - setup  # the planner charges a new group separately
        for a in stale:
            self.actor_version[a] = self._weights_version
            # one broadcast serves all targets: each is charged the whole transfer
            previous = self.profile.sync_s.get(a)
            self.profile.sync_s[a] = steady if previous is None else 0.5 * previous + 0.5 * steady
        # an actor not measured yet is expected to cost what the measured ones did
        measured = list(self.profile.sync_s.values())
        self.profile.default_sync_s = sum(measured) / len(measured)
        return elapsed

    def on_init_end(self):
        super().on_init_end()
        self._weights_version = self.global_steps
        # Two warm-up syncs of every standalone actor before the first step. The first sets up the
        # transfer group and takes longer than a step's sync; the planner's estimates start from
        # the second.
        if self.standalone_ids and self.standalone_checkpoint_manager is not None:
            first = self._sync_standalone(self.standalone_ids, learn_regroup=False)
            for a in self.standalone_ids:
                self.actor_version[a] = None
            self.profile.sync_s.clear()
            second = self._sync_standalone(self.standalone_ids, learn_regroup=False)
            print(f"[xrlhf] warm-up weight sync of {len(self.standalone_ids)} standalone actors: {first:.1f}s, {second:.1f}s")

    def on_step_end(self):
        super().on_step_end()  # updates the co-located actor's weights
        self._weights_version = self.global_steps
        self._close_step()

    def on_validate_begin(self):
        self._sync_standalone(self.standalone_ids)
        ray.get(self.router.begin_validation.remote(self.colocated_ids + self.standalone_ids))

    # ------------------------------------------------------------------ planning
    def _encode_prompt(self, messages: Any) -> list[int]:
        kwargs = dict(self.config.data.get("apply_chat_template_kwargs", {}) or {})
        ids = self.tokenizer.apply_chat_template(list(messages), add_generation_prompt=True, tokenize=True, **kwargs)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return list(ids)

    def _prompt_specs(self, batch) -> list[PromptSpec]:
        uids = [str(u) for u in _as_list(tu.get(batch, "uid"))]
        raw = _as_list(tu.get(batch, "raw_prompt"))
        index = _as_list(tu.get(batch, "index"))
        source = _as_list(tu.get(batch, "data_source"))
        extra = _as_list(tu.get(batch, "extra_info"))
        n = int(self.config.actor_rollout_ref.rollout.n)
        specs = []
        for i, uid in enumerate(uids):
            ids = self._encode_prompt(raw[i])
            key = f"{source[i]}:{index[i]}" if index and source else str(hash(tuple(ids)))
            info = extra[i] if i < len(extra) and isinstance(extra[i], dict) else {}
            answer = info.get("answer")
            ref_len = len(self.tokenizer.encode(answer, add_special_tokens=False)) if isinstance(answer, str) and answer else None
            specs.append(PromptSpec(uid=uid, key=key, n=n, prompt_len=len(ids), ref_len=ref_len))
        return specs

    def _submit_batch_to_rollout(self, batch) -> int:
        if self._plan is not None and self._plan.step == self.global_steps:
            # a refill inside the running step: the router sends prompts it has no plan for to the
            # least-loaded actor of the step
            return super()._submit_batch_to_rollout(batch)
        now = time.time()
        self._t = {"submit": now}
        if self._ledger is None:  # on_step_begin did not run (warm-up submissions)
            self._open_step(now)
        # after the warm-up syncs or a validation on every actor the standalone actors already
        # hold these weights
        synced = [a for a in self.standalone_ids if self.actor_version.get(a) == self._weights_version]
        plan = self.planner.plan(self.global_steps, self._prompt_specs(batch), synced=synced, sync_group=self._sync_group)
        self._plan = plan
        stale = [a for a in plan.actors if a in self.actor_version and self.actor_version[a] != self._weights_version]
        # the xrlhf system starts the co-located actor when the step's weight sync has ended
        self._held = list(self.colocated_ids) if self.xcfg.is_xrlhf and stale else []
        ready = [a for a in self.colocated_ids if a not in self._held]
        ray.get(self.router.begin_step.remote(self.global_steps, plan.to_dict(), ready=ready))
        self._t["gen_start"] = time.time()
        return super()._submit_batch_to_rollout(batch)

    # ------------------------------------------------------------------ step hooks
    def _open_step(self, t: float) -> None:
        self._ledger = StepLedger(step=self.global_steps, t_start=t, learner_gpus=self.learner_gpus)
        self._xmetrics = {}
        self._record = {}

    def on_step_begin(self):
        super().on_step_begin()
        self._open_step(time.time())

    def on_sample_begin(self):
        super().on_sample_begin()
        selected = [a for a in (self._plan.actors if self._plan else []) if a in self.actor_version]
        start = time.time()
        self._t["sync_start"] = start
        elapsed = self._sync_standalone(selected)
        self._t["sync_end"] = time.time()
        ray.get(self.router.mark_ready.remote(selected + self._held))
        self._held = []
        self._xmetrics["xrlhf/time/standalone_sync"] = elapsed
        if self._ledger is not None and elapsed > 0:
            self._ledger.learner("sync", start, start + elapsed)

    def on_sample_end(self):
        t_sample = time.time()
        ray.get(self.router.wait_step_done.remote(30.0))
        summary = ray.get(self.router.step_summary.remote())
        super().on_sample_end()
        self._t["sample_end"] = t_sample
        plan, ledger = self._plan, self._ledger
        gen_start = self._t.get("gen_start", t_sample)
        if ledger is not None and plan is not None:
            last_done = gen_start
            for aid in plan.actors:
                spec = self.actor_specs[aid]
                end = summary["actors"].get(aid, {}).get("t_done") or t_sample
                last_done = max(last_done, end)
                # a standalone actor is activated when its weight sync starts
                start = gen_start if spec.colocated else self._t.get("sync_start", gen_start)
                ledger.actor(aid, spec.gpus, start, end, colocated=spec.colocated)
            ledger.generation(gen_start, last_done)
            ledger.learner("prep", ledger.t_start, gen_start)
        busy = {}
        for aid, run in summary.get("actors", {}).items():
            # actors that sent work away or took some in ran a different share than planned
            if run.get("t_first_start") and run.get("t_done") and not (run.get("migrated_out") or run.get("migrated_in")):
                busy[aid] = run["t_done"] - run["t_first_start"]
        self._xmetrics.update(self.planner.observe(self.global_steps, summary.get("lengths", {}), busy))
        if plan is not None:
            self._xmetrics["xrlhf/plan/num_actors"] = len(plan.actors)
            self._xmetrics["xrlhf/plan/est_time"] = plan.chosen.get("time", 0.0)
            self._xmetrics["xrlhf/migrate/moved"] = sum(a.get("migrated_out", 0) for a in summary["actors"].values())
        self._record = {"router": summary, "plan": plan.to_dict() if plan is not None else None}

    def _close_step(self) -> None:
        ledger = self._ledger
        if ledger is None:
            return
        t_end = time.time()
        if "sample_end" in self._t:
            ledger.learner("learn", self._t["sample_end"], t_end)
        metrics = ledger.close(t_end)
        metrics.update(self._xmetrics)
        self.trace.write({**ledger.record, **self._record, "metrics": metrics, "timing": dict(self._t)})
        pending = getattr(self, "_pending_sync_metrics", None) or {}
        pending.update(metrics)
        self._pending_sync_metrics = pending
        self._ledger = None
        self._plan = None

    # ------------------------------------------------------------------ checkpoints
    def _save_checkpoint(self):
        super()._save_checkpoint()
        folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")
        if os.path.isdir(folder):
            with open(os.path.join(folder, SCHEDULER_STATE_FILE), "w") as f:
                json.dump(self.planner.state_dict(), f)

    def _load_checkpoint(self):
        super()._load_checkpoint()
        if not self.global_steps:
            return
        path = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}", SCHEDULER_STATE_FILE)
        if os.path.isfile(path):
            with open(path) as f:
                self._pending_scheduler_state = json.load(f)
