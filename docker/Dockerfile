# Thin runtime for the testbed: OS packages only. Python packages live in a virtual environment
# on the mounted home directory (scripts/setup_env.sh), so rebuilding this image is cheap.
# CUDA comes from the PyTorch/vLLM wheels and the NVIDIA container runtime.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git curl ca-certificates \
        python3.12 python3.12-dev python3.12-venv python3-pip \
        libnuma1 libnuma-dev libibverbs1 iproute2 procps less \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --break-system-packages --no-cache-dir uv

# run as the workspace user (uid 1000) with the workspace home mounted at /home/coder
RUN usermod -l coder -d /home/coder ubuntu && groupmod -n coder ubuntu
USER coder
ENV HOME=/home/coder
