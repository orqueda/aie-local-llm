#!/bin/bash
# Start vLLM with an LMCache server beside it for its KV cache, in two containers. A wrapper around the
# launcher, which checks that the model fits in memory and returns once it answers. Models are in
# config/models.yaml. The server has no network and listens on a Unix socket: call it through the gateway, or
# pass --tcp for 127.0.0.1:8001.
#
# VLLM_MODEL, VLLM_PORT, VLLM_MAX_MODEL_LEN, VLLM_GPU_MEMORY_UTILIZATION, VLLM_EXTRA_ARGS and
# VLLM_LMCACHE_IMAGE override the file. LMCACHE_MAX_LOCAL_CPU_SIZE sets the size of the LMCache server's
# cache in host memory, in GiB; what it adds to the file's size is counted in the fit check. Arguments are
# passed on.
#
# A start downloads nothing. Once first: uv run python -m app.aux_models fetch qwen2.5-3b-lmcache
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# Variables in the repository's .env (see .env.example) apply here as well.
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

export VLLM_IMAGE="${VLLM_LMCACHE_IMAGE:-}"

exec uv run python -m app.aux_models up --default qwen2.5-3b-lmcache --env-prefix VLLM_ "$@"
