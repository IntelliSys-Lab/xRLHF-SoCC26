"""Entry point: ``python -m xrlhf.train <hydra overrides>``.

Same as ``python -m verl.trainer.main_ppo`` except that the task runner builds
``XRLHFTrainer`` (VERL's sync trainer plus the xRLHF actor pool) and the config adds the
``xrlhf:`` block (see ``xrlhf/config/xrlhf_trainer.yaml``).
"""

from __future__ import annotations

import os
from pprint import pprint

import hydra
import ray
from omegaconf import DictConfig, OmegaConf, open_dict
import torch
from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.logging_utils import configure_verl_logging

from xrlhf.scheduler.config import XRLHFConfig

# the xrlhf system's weight-sync engine (xrlhf/runtime/weights.py)
SYNC_BACKEND = "xrlhf_nccl"
CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config")
AGENT_LOOP_CONFIG = os.path.join(CONFIG_DIR, "agent_loop.yaml")


class _XRLHFTaskRunner:
    """VERL's ``TaskRunnerV1`` with ``XRLHFTrainer`` in place of the registry's sync trainer."""

    def __init__(self):
        self.config = None
        self.trainer = None
        self.agent_loop_manager = None
        threads = str(os.cpu_count() or 1)
        os.environ["OMP_NUM_THREADS"] = threads
        torch.set_num_threads(int(threads))

    def init_agent_loop_manager(self):
        from verl.trainer.ppo.v1 import AgentLoopManagerTQ

        fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        manager_cls = load_class_from_fqn(fqn, "AgentLoopManager") if fqn else AgentLoopManagerTQ
        self.agent_loop_manager = manager_cls.create(
            config=self.config,
            llm_client=self.trainer.get_llm_client(),
            teacher_client=self.trainer.get_teacher_client(),
            reward_loop_worker_handles=self.trainer.get_reward_handles(),
        )

    def run(self, config: DictConfig):
        configure_verl_logging()

        import transfer_queue as tq

        from xrlhf.runtime.trainer import XRLHFTrainer

        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config

        tq.init(config.transfer_queue)
        succeeded = False
        try:
            self.trainer = XRLHFTrainer(config=config)
            self.trainer.init()
            self.init_agent_loop_manager()
            self.trainer.fit(self.agent_loop_manager)
            succeeded = True
        finally:
            try:
                if self.trainer is not None:
                    self.trainer.close_dataloaders()
            finally:
                try:
                    tracking = getattr(self.trainer, "logger", None)
                    if tracking is not None:
                        tracking.finish(exit_code=0 if succeeded else 1)
                finally:
                    tq.close()


XRLHFTaskRunner = ray.remote(_XRLHFTaskRunner)


def prepare_config(config: DictConfig) -> DictConfig:
    """Validate the xrlhf block, point VERL at the plugin's agent loop and pick the weight-sync
    engine of the system (the trainer adds what the xrlhf_nccl engine needs)."""
    xcfg = XRLHFConfig.from_dict(OmegaConf.to_container(config.xrlhf, resolve=True))
    if config.trainer.v1.trainer_mode != "sync":
        raise ValueError("xRLHF runs on VERL's sync trainer: set trainer.v1.trainer_mode=sync")
    rollout = config.actor_rollout_ref.rollout
    with open_dict(config):
        if not rollout.agent.agent_loop_config_path:
            rollout.agent.agent_loop_config_path = AGENT_LOOP_CONFIG
        rollout.checkpoint_engine.backend = SYNC_BACKEND if xcfg.is_xrlhf else "vllm_nccl"
    return config


@hydra.main(config_path="config", config_name="xrlhf_trainer", version_base=None)
def main(config: DictConfig) -> None:
    auto_set_device(config)
    config = prepare_config(config)
    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=need_critic(config),
    )
    run_ppo(config, task_runner_class=XRLHFTaskRunner)


if __name__ == "__main__":
    main()
