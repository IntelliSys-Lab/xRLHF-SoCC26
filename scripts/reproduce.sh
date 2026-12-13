#!/usr/bin/env bash
# Run both systems on one workload, one after the other, in the testbed container
# (scripts/container.sh).
#
#   TAG=gsm8k DATA=~/data/gsm8k_1280 EPOCHS=2 scripts/reproduce.sh
#
# Writes ~/xrlhf/outputs/<TAG>_<system> and ~/xrlhf/logs/<TAG>_<system>.log. Every setting of
# scripts/run.sh can be given in the environment; extra arguments are passed to both runs as
# Hydra overrides.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE"

TAG=${TAG:?set TAG, e.g. gsm8k}
SYSTEMS=${SYSTEMS:-xrlhf verl}
LOGS=${LOGS:-$HOME/xrlhf/logs}
OUT=${OUT:-$HOME/xrlhf/outputs}
mkdir -p "$LOGS" "$OUT"

settings=()
for var in MODEL DATA EPOCHS STEPS BATCH MINI_BATCH MICRO LOGP_MICRO RESP_LEN PROFILE COLOC_MEM GPU_ORDER \
           TEST_FREQ REWARD_WORKERS; do
  [ -n "${!var:-}" ] && settings+=("$var=${!var}")
done
overrides=""
for arg in "$@"; do overrides+=" $(printf '%q' "$arg")"; done

for sys in $SYSTEMS; do
  exp="${TAG}_${sys}"
  rm -rf "${OUT:?}/$exp"
  echo "$(date -u +%FT%T) start $exp"
  scripts/container.sh exec "${settings[*]} OUT=$OUT SYSTEM=$sys EXP=$exp scripts/run.sh$overrides" \
    > "$LOGS/$exp.log" 2>&1 < /dev/null
  rc=$?
  echo "$(date -u +%FT%T) end $exp rc=$rc"
  # leave no Ray or vLLM process behind for the next run
  scripts/container.sh exec "pkill -f '[x]rlhf.train'; ray stop --force" > /dev/null 2>&1
  sleep 10
done
