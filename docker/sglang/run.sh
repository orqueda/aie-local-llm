#!/bin/bash
# Start SGLang. A wrapper around the launcher, which checks that the model fits in memory and returns once
# it answers. The server has no network and is reached on a Unix socket, through a sidecar: call it through
# the gateway, or pass --tcp for 127.0.0.1:30000. Models are in config/models.yaml.
#
# SGLANG_MODEL, SGLANG_PORT, SGLANG_CONTEXT_LENGTH, SGLANG_MEM_FRACTION_STATIC, SGLANG_ATTENTION_BACKEND,
# SGLANG_IMAGE and SGLANG_EXTRA_ARGS override the file. Arguments are passed on.
#
# A start downloads nothing. Once first: uv run python -m app.aux_models fetch qwen2.5-3b-sglang
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# Variables in the repository's .env (see .env.example) apply here as well.
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

export SGLANG_MAX_MODEL_LEN="${SGLANG_CONTEXT_LENGTH:-}"
export SGLANG_GPU_MEMORY_UTILIZATION="${SGLANG_MEM_FRACTION_STATIC:-}"
if [ -n "${SGLANG_ATTENTION_BACKEND:-}" ]; then
  export SGLANG_EXTRA_ARGS="--attention-backend ${SGLANG_ATTENTION_BACKEND} ${SGLANG_EXTRA_ARGS:-}"
fi

exec uv run python -m app.aux_models up --default qwen2.5-3b-sglang --env-prefix SGLANG_ "$@"
