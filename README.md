# xRLHF-SoCC26

---

This repo contains a demo implementation of the paper,
[xRLHF: Efficient RLHF with Serverless Rollout Actors](https://doi.org/10.1145/3828161.3857868).

> Reinforcement Learning from Human Feedback (RLHF) is widely used to align Large Language Models
> (LLMs) with human preferences and can also improve reasoning on complex tasks. However, RLHF
> training is highly resource-intensive because inference and training coexist, creating dynamic
> resource demands. Existing RLHF frameworks rely on serverful infrastructures, which handle this
> variability poorly and often waste resources because of idle time during synchronous training.
>
> We present xRLHF, the first scalable training framework for synchronous RLHF, built with a
> centralized learner and serverless rollout actors. xRLHF adapts to dynamic resource demands,
> pre-computes shared prefixes to avoid repeated computation, and uses a cost-aware actor scaling
> strategy and efficient workload assignment to reduce cost and idle time. Experiments show that
> xRLHF speeds up training by 1.14–1.35× while reducing cost by 25.81–44.8% on the physical
> cluster with 16 L40S GPUs, and achieves 1.23× speedup with 38.7% lower cost in the large-scale
> Vidur simulation.

---

This repo implements xRLHF as a plugin for the latest [VERL](https://github.com/verl-project/verl)
release (v0.10.0, with [vLLM](https://github.com/vllm-project/vllm) 0.34.0 for rollout), so that
xRLHF can be used with an unmodified VERL installation. The plugin adds its own trainer, router,
LLM client, agent loop and weight-sync engine through VERL's extension points, and leaves VERL's
algorithms, models and configuration as they are. We thank the VERL team for their codebase!

## Architecture

![Architecture: the xrlhf plugin on top of VERL, FSDP and vLLM](assets/architecture.svg)

`python -m xrlhf.train` is VERL's `main_ppo` with the plugin's task runner. VERL v0.10.0 and
vLLM 0.34.0 stay as released; the plugin attaches through VERL's own extension points:

| VERL extension point | Plugin component |
|---|---|
| `run_ppo(task_runner_class=...)`, the step hooks of `PPOTrainerSync` | `XRLHFTrainer`: starts the standalone vLLM actors next to VERL's FSDP learner and its co-located vLLM engine, and plans every step with the `StepPlanner` |
| the rollout load-balancer protocol | `XRLHFRouter`: sends each request to its planned actor and releases an actor when its share is done |
| `get_llm_client()`, `rollout.agent.agent_loop_config_path` | `XRLHFClient`, `XRLHFSingleTurnAgentLoop`: tag each request with its prompt, resume migrated requests |
| `checkpoint_engine.custom_backend_module` | `xrlhf_nccl`: VERL's NCCL weight transfer with the weights cast to bf16 on the learner |

## Layout

```
xrlhf/scheduler/     planning core: predictor, assignment, scaling, placement, router state
xrlhf/accounting.py  GPU-second ledger and per-step trace
xrlhf/runtime/       VERL bindings: trainer, router actor, client, agent loop, weight sync
xrlhf/data/          GSM8K and LiveCodeBench preparation and rewards
xrlhf/config/        Hydra config: VERL's ppo_trainer plus the `xrlhf:` block
scripts/             environment, runs, profiling, report and plots
assets/              the architecture diagram
```

## Setup

The jobs run in a container with a large `/dev/shm` (Ray's object store and NCCL need it). The
Python environment lives on the mounted home directory: VERL v0.10.0's locked package set, VERL
itself and this plugin.

```bash
scripts/container.sh build && scripts/container.sh up
scripts/container.sh exec scripts/setup_env.sh
```

Model, data and the decode profile of one rollout actor (same model and tensor-parallel size as
the actors; here two GPUs for TP-2):

```bash
scripts/container.sh exec "hf download Qwen/Qwen2.5-3B-Instruct"
scripts/container.sh exec "python -m xrlhf.data.prepare --dataset gsm8k --out ~/data/gsm8k_1280 --max_train 1280"
scripts/container.sh exec "python -m xrlhf.data.prepare --dataset livecodebench --out ~/data/livecodebench"
scripts/container.sh exec "CUDA_VISIBLE_DEVICES=0,3 python scripts/profile_actors.py --model Qwen/Qwen2.5-3B-Instruct --tp 2 --out ~/xrlhf/profiles/qwen2.5-3b-tp2.json"
```

An actor's tensor-parallel group and the learner's ranks should sit on GPUs joined by NVLink
where the node has it. Ray hands out GPUs in index order; `GPU_ORDER` reorders them (`auto` puts
the NVLink-bridged pairs from `nvidia-smi topo -m` next to each other, for TP-2 actors and a
2-GPU learner; or give a list such as `GPU_ORDER=0,3,1,4,2,7,5,6`).

## Runs

`scripts/run.sh` launches one run (`SYSTEM=xrlhf`, or `SYSTEM=verl` for the paper's baseline); `scripts/reproduce.sh`
runs both systems on one workload, one after the other, in the container. The examples use one
8-GPU node with the defaults of `xrlhf/config/xrlhf_trainer.yaml`: the learner and its
co-located actor on 2 GPUs, three TP-2 standalone actors on the other 6. Qwen2.5-3B-Instruct,
GRPO with 3 responses per prompt, responses up to 2,048 tokens, two epochs:

```bash
# GSM8K: 1,280 prompts, 128 per step
TAG=gsm8k DATA=~/data/gsm8k_1280 EPOCHS=2 TEST_FREQ=10 GPU_ORDER=auto \
  PROFILE=~/xrlhf/profiles/qwen2.5-3b-tp2.json scripts/reproduce.sh

# LiveCodeBench: 64 problems per step, the code tests on 32 reward workers
TAG=lcb DATA=~/data/livecodebench EPOCHS=2 BATCH=64 MINI_BATCH=32 MICRO=2 LOGP_MICRO=4 \
  REWARD_WORKERS=32 GPU_ORDER=auto PROFILE=~/xrlhf/profiles/qwen2.5-3b-tp2.json scripts/reproduce.sh
```

Each run writes `~/xrlhf/outputs/<TAG>_<system>/` with VERL's console log (`log.txt`) and the
plugin's per-step trace (`trace/steps.jsonl`).

<details>
<summary>Modify the GPU cluster setup</summary>

The GPU split is VERL's own configuration; pass these settings as Hydra overrides to `run.sh` or
`reproduce.sh`:

- **Learner** (FSDP and the co-located vLLM engine): `trainer.nnodes` × `trainer.n_gpus_per_node`
  GPUs.
- **Standalone actors**: `actor_rollout_ref.rollout.nnodes` ×
  `actor_rollout_ref.rollout.n_gpus_per_node` GPUs, with
  `actor_rollout_ref.rollout.tensor_model_parallel_size` GPUs per actor.
- **Actor counts**: `xrlhf.max_actors` caps the xrlhf system's actors (co-located and standalone
  together); `xrlhf.static_num_actors` sets the verl system's.

To run on several nodes:

1. Start a Ray cluster in the containers: `ray start --head` on one node,
   `ray start --address=<head>:6379` on the others. Set `CUDA_VISIBLE_DEVICES` on each node in
   place of `GPU_ORDER`.
2. Launch `run.sh` on the head node; VERL joins the running cluster. Do not use `reproduce.sh`
   there: it stops Ray between runs.

The planner prefers standalone actors on the learner's node, then the others by measured sync
time. VERL's own guide: [multi-node training](https://github.com/verl-project/verl/blob/v0.10.0/docs/start/multinode.rst).

</details>

<details>
<summary>Modify the training setup</summary>

Everything outside the `xrlhf:` block is VERL's own configuration, so training settings change as
they do in VERL. `scripts/run.sh` sets the defaults used above (GRPO with 3 responses per prompt,
KL loss, learning rate, batch sizes); Hydra overrides after `run.sh` or `reproduce.sh` replace
them, for example:

```bash
SYSTEM=xrlhf scripts/run.sh actor_rollout_ref.rollout.n=5 actor_rollout_ref.actor.optim.lr=2e-6
```

VERL's documentation (v0.10.0):

- [Config explanation](https://github.com/verl-project/verl/blob/v0.10.0/docs/examples/config.rst): every setting of `ppo_trainer`.
- Algorithms, chosen with `algorithm.adv_estimator`: [GRPO](https://github.com/verl-project/verl/blob/v0.10.0/docs/algo/grpo.md),
  [PPO](https://github.com/verl-project/verl/blob/v0.10.0/docs/algo/ppo.md), [other algorithms and their baselines](https://github.com/verl-project/verl/blob/v0.10.0/docs/algo/baseline.md).
- Other datasets: [data preparation](https://github.com/verl-project/verl/blob/v0.10.0/docs/preparation/prepare_data.rst) and
  [reward functions](https://github.com/verl-project/verl/blob/v0.10.0/docs/preparation/reward_function.rst).

Keep what the plugin relies on:

- VERL's synchronous v1 trainer (`trainer.v1.trainer_mode=sync`).
- The vLLM rollout (`actor_rollout_ref.rollout.name=vllm`) and the plugin's single-turn agent
  loop; multi-turn and tool-calling agent loops are not supported.
- A stable prompt id in each row's `extra_info.index`, for the length predictor; a reference
  answer in `extra_info.answer` improves its first-epoch predictions.
- A decode profile (`scripts/profile_actors.py`) for each new model or tensor-parallel size.

</details>

## Report and plots

`scripts/compare.py` reports step time, generation time and GPU-seconds per step;
`scripts/plot.py` draws them as bars (`pip install -e '.[plot]'`). GPU-seconds charge a standalone
actor from the start of its weight sync to the end of its share of the step, and the learner's
GPUs while they are busy. Means start at step 3, after the engines' warm-up. Two runs never
generate the same tokens, so `--equal-lengths` compares every run at the response lengths of a
reference run (a regression on the steps' mean and longest response lengths, with its standard
error).

```bash
OUT=~/xrlhf/outputs
python scripts/compare.py $OUT/gsm8k_xrlhf $OUT/gsm8k_verl --equal-lengths $OUT/gsm8k_verl
python scripts/plot.py --out xrlhf_verl.png --equal-lengths VERL \
  --group "GSM8K, Qwen2.5-3B" xRLHF=$OUT/gsm8k_xrlhf VERL=$OUT/gsm8k_verl \
  --group "LiveCodeBench, Qwen2.5-3B" xRLHF=$OUT/lcb_xrlhf VERL=$OUT/lcb_verl
```

## Tests

The planning core, router and report tools are tested on CPU without VERL:

```bash
pip install -e '.[test,plot]'
pytest
```

## Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{wei2026xrlhf,
  title     = {{xRLHF}: Efficient {RLHF} with Serverless Rollout Actors},
  author    = {Wei, Rui and Yu, Hanfei and Tiwari, Devesh and Li, Jian and Park, Seung-Jong and Wang, Hao},
  booktitle = {ACM Symposium on Cloud Computing Volume 2 (SoCC '26 Vol. 2)},
  year      = {2026},
  month     = nov,
  location  = {Singapore, Singapore},
  publisher = {ACM},
  address   = {New York, NY, USA},
  numpages  = {16},
  isbn      = {979-8-4007-2816-7},
  doi       = {10.1145/3828161.3857868},
  url       = {https://doi.org/10.1145/3828161.3857868}
}
```
