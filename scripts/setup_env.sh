#!/usr/bin/env bash
# Create the testbed environment: released VERL v0.10.0 + vLLM 0.34.0 (unmodified) + this plugin.
#
#   scripts/container.sh exec scripts/setup_env.sh
#
# The package set is VERL v0.10.0's own uv.lock for its `vllm` + `fsdp` extras, so versions
# (torch 2.14.0+cu130, Ray, CUDA compiler, TileLang, FlashAttention, ...) are the ones VERL tests
# with. Only the Megatron / TransformerEngine / DeepEP / apex packages are left out: FSDP training
# with vLLM rollout does not use them. Needs about 15 GB; the uv cache is removed afterwards.
# Models and data are fetched separately (README.md, Setup).
set -euo pipefail

ENV_DIR=${ENV_DIR:-$HOME/xrlhf/env}
VERL_TAG=${VERL_TAG:-v0.10.0}
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(dirname "$ENV_DIR")
# keep the cache on the same filesystem as the environment so uv can hardlink instead of copy
export UV_CACHE_DIR=${UV_CACHE_DIR:-$WORK/.uv-cache}

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user --break-system-packages uv
  export PATH="$HOME/.local/bin:$PATH"
fi

# 1. VERL's locked requirements
LOCK_DIR=$WORK/verl-$VERL_TAG
if [ ! -f "$LOCK_DIR/uv.lock" ]; then
  rm -rf "$LOCK_DIR"
  git clone --quiet --depth 1 --branch "$VERL_TAG" https://github.com/verl-project/verl.git "$LOCK_DIR"
fi
REQS=$WORK/requirements-verl-$VERL_TAG.txt
(cd "$LOCK_DIR" && uv export --frozen --extra vllm --extra fsdp --no-emit-project --no-hashes \
    --no-header --no-annotate --python 3.12) \
  | grep -v -E '^(apex|deep-ep|megatron-bridge|transformer-engine|nvdlfw-inspect)==' > "$REQS"
echo "$(wc -l < "$REQS") locked packages -> $REQS"

# 2. a fresh environment holding exactly that set, then VERL itself and the plugin
uv venv --clear "$ENV_DIR" --python 3.12
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
uv pip sync "$REQS" \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url "https://verl-project.github.io/verl-wheelhouse/cu130/torch2.14/simple/" \
  --index-strategy unsafe-best-match
uv pip install --no-deps "verl==${VERL_TAG#v}"
uv pip install --no-deps -e "$HERE"

# 3. record exactly what is installed, so "unmodified VERL/vLLM" can be checked later
python - <<'EOF'
import hashlib, importlib.metadata as md, pathlib
for pkg in ("verl", "vllm", "torch", "ray", "transformers", "flash-attn", "tilelang"):
    print(pkg, md.version(pkg))
for pkg in ("verl", "vllm"):
    dist = md.distribution(pkg)
    h = hashlib.sha256()
    for f in sorted(dist.files or [], key=str):
        p = pathlib.Path(dist.locate_file(f))
        if p.suffix == ".py" and p.is_file():
            h.update(str(f).encode()); h.update(p.read_bytes())
    print(f"{pkg} source sha256 {h.hexdigest()}")
EOF
uv pip check || true

uv cache clean || true
rm -rf "$UV_CACHE_DIR"
echo "environment ready: source $ENV_DIR/bin/activate"
