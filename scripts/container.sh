#!/usr/bin/env bash
# Build and run the testbed container. A workspace whose /dev/shm is tiny cannot host Ray's object
# store or NCCL's shared-memory transport, so jobs run in a container with its own large /dev/shm.
# --init reaps the processes Ray and vLLM leave behind.
#
#   scripts/container.sh build          build the image
#   scripts/container.sh up             start the long-lived container (idempotent)
#   scripts/container.sh exec CMD...    run a command in it (login shell, venv active if present)
#   scripts/container.sh down           stop and remove it
set -euo pipefail

IMAGE=${XRLHF_IMAGE:-xrlhf-runtime:latest}
NAME=${XRLHF_CONTAINER:-xrlhf}
SHM=${XRLHF_SHM:-64g}
ENV_DIR=${ENV_DIR:-$HOME/xrlhf/env}
HERE=$(cd "$(dirname "$0")/.." && pwd)

case "${1:-}" in
  build)
    docker build -t "$IMAGE" -f "$HERE/docker/Dockerfile" "$HERE/docker"
    ;;
  up)
    if [ -z "$(docker ps -q -f name="^${NAME}$")" ]; then
      docker rm -f "$NAME" >/dev/null 2>&1 || true
      # extra flags (e.g. --ulimit memlock=-1, which a nested container may not be allowed to set)
      # go in XRLHF_DOCKER_ARGS
      # shellcheck disable=SC2086
      docker run -d --init --name "$NAME" --gpus all --network host --shm-size "$SHM" \
        ${XRLHF_DOCKER_ARGS:-} -v "$HOME:$HOME" -w "$HERE" "$IMAGE" sleep infinity >/dev/null
    fi
    docker ps -f name="^${NAME}$" --format "{{.Names}} {{.Status}}"
    ;;
  exec)
    shift
    tty=(); [ -t 0 ] && tty=(-it)
    docker exec "${tty[@]}" -w "$HERE" "$NAME" bash -lc \
      "[ -f '$ENV_DIR/bin/activate' ] && source '$ENV_DIR/bin/activate'; $*"
    ;;
  down)
    docker rm -f "$NAME"
    ;;
  *)
    echo "usage: $0 build|up|exec CMD...|down" >&2; exit 2
    ;;
esac
