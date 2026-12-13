#!/usr/bin/env bash
# Launch one training run (the GPU split: xrlhf/config/xrlhf_trainer.yaml, or Hydra overrides).
#
#   SYSTEM=xrlhf ./scripts/run.sh [hydra overrides...]   # xRLHF
#   SYSTEM=verl  ./scripts/run.sh [hydra overrides...]   # the paper's baseline: a fixed actor count,
#                                                        # VERL's request routing and weight sync
#
# Environment: MODEL, DATA (dir with train/test.parquet), EPOCHS or STEPS, BATCH, MINI_BATCH,
# MICRO / LOGP_MICRO (per-GPU micro-batches), RESP_LEN, PROFILE (decode profile from
# scripts/profile_actors.py), COLOC_MEM, GPU_ORDER, TEST_FREQ (validate every N steps; -1 = never),
# REWARD_WORKERS, OUT, EXP. The run writes OUT/EXP/log.txt and OUT/EXP/trace/steps.jsonl.
set -euo pipefail

SYSTEM=${SYSTEM:-xrlhf}
MODEL=${MODEL:-Qwen/Qwen2.5-3B-Instruct}
DATA=${DATA:-$HOME/data/gsm8k}
EPOCHS=${EPOCHS:-}
STEPS=${STEPS:-20}
BATCH=${BATCH:-128}
MINI_BATCH=${MINI_BATCH:-64}
MICRO=${MICRO:-4}
LOGP_MICRO=${LOGP_MICRO:-8}
RESP_LEN=${RESP_LEN:-2048}
PROFILE=${PROFILE:-}
# vLLM memory share on the learner's GPUs: the 2-GPU learner keeps its FSDP parameters and
# optimizer state resident while the co-located engine generates
COLOC_MEM=${COLOC_MEM:-0.25}
OUT=${OUT:-$PWD/outputs}
EXP=${EXP:-${SYSTEM}_$(basename "$DATA")_$(date +%m%d_%H%M%S)}
HERE=$(cd "$(dirname "$0")/.." && pwd)

case "$SYSTEM" in
  xrlhf|verl) ;;
  *) echo "unknown SYSTEM=$SYSTEM (xrlhf or verl)" >&2; exit 2 ;;
esac
# NCCL's cuMem path fails inside nested containers ("unhandled system error" in the weight transfer)
export NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-0}
# GPU_ORDER lists the GPUs so that consecutive pairs share an NVLink bridge (Ray hands out GPUs in
# this order, e.g. two per TP-2 actor and two for the learner: 0,3,1,4,2,7,5,6. GPU_ORDER=auto
# reads the bridges from `nvidia-smi topo -m`.
if [ "${GPU_ORDER:-}" = auto ]; then GPU_ORDER=$(python -m xrlhf.scheduler.topology); fi
if [ -n "${GPU_ORDER:-}" ]; then export CUDA_VISIBLE_DEVICES=$GPU_ORDER; fi

args=(
  data.train_files="$DATA/train.parquet"
  data.val_files="$DATA/test.parquet"
  data.train_batch_size="$BATCH"
  data.max_prompt_length=1024
  data.max_response_length="$RESP_LEN"
  data.filter_overlong_prompts=True
  algorithm.adv_estimator=grpo
  algorithm.use_kl_in_reward=False
  actor_rollout_ref.model.path="$MODEL"
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  # the Triton backend of the fused loss kernel needs no CUDA compiler (TileLang's JIT does)
  actor_rollout_ref.model.fused_kernel_options.impl_backend=triton
  actor_rollout_ref.actor.optim.lr=1e-6
  actor_rollout_ref.actor.ppo_mini_batch_size="$MINI_BATCH"
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$MICRO"
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef=0.001
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
  actor_rollout_ref.rollout.n=3
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$LOGP_MICRO"
  actor_rollout_ref.rollout.gpu_memory_utilization="$COLOC_MEM"
  actor_rollout_ref.rollout.standalone_gpu_memory_utilization=0.85
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$LOGP_MICRO"
  reward.custom_reward_function.path="$HERE/xrlhf/data/reward.py"
  reward.custom_reward_function.name=compute_score
  reward.num_workers="${REWARD_WORKERS:-8}"
  trainer.logger='["console"]'
  trainer.project_name=xrlhf
  trainer.experiment_name="$EXP"
  trainer.default_local_dir="$OUT/$EXP/ckpt"
  trainer.save_freq=-1
  trainer.test_freq="${TEST_FREQ:--1}"
  trainer.val_before_train=False
  xrlhf.system="$SYSTEM"
  xrlhf.trace_dir="$OUT/$EXP/trace"
)
if [ -n "$EPOCHS" ]; then args+=(trainer.total_epochs="$EPOCHS"); else args+=(trainer.total_training_steps="$STEPS"); fi
[ -n "$PROFILE" ] && args+=(xrlhf.profile_path="$PROFILE")

mkdir -p "$OUT/$EXP"
python -m xrlhf.train "${args[@]}" "$@" 2>&1 | tee "$OUT/$EXP/log.txt"
