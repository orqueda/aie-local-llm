#!/bin/bash
# Start llama.cpp's server for a GGUF model, on 127.0.0.1:8002. A wrapper around the launcher, which
# checks that the model fits in memory and returns once it answers. Models are in config/models.yaml.
# The GGUF file is read from the shared Hugging Face cache; download it first, e.g.:
#   uvx --from 'huggingface_hub[cli]' hf download ggml-org/Qwen3.8-27B-GGUF Qwen3.8-27B-Q8_0.gguf
#
# LLAMACPP_HF_REPO and LLAMACPP_HF_FILE pick another file (one that is not in config/models.yaml also needs
# --memory GIB). LLAMACPP_PORT, LLAMACPP_CTX_SIZE, LLAMACPP_PARALLEL, LLAMACPP_MODEL_ALIAS,
# LLAMACPP_IMAGE and LLAMACPP_EXTRA_ARGS override the file. Arguments are passed on.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# Variables in the repository's .env (see .env.example) apply here as well.
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

export LLAMACPP_MODEL="${LLAMACPP_HF_REPO:-}"
export LLAMACPP_GGUF="${LLAMACPP_HF_FILE:-}"
export LLAMACPP_MAX_MODEL_LEN="${LLAMACPP_CTX_SIZE:-}"
if [ -n "${LLAMACPP_PARALLEL:-}" ]; then
  export LLAMACPP_EXTRA_ARGS="--parallel ${LLAMACPP_PARALLEL} ${LLAMACPP_EXTRA_ARGS:-}"
fi
if [ -n "${LLAMACPP_MODEL_ALIAS:-}" ]; then
  export LLAMACPP_EXTRA_ARGS="--alias ${LLAMACPP_MODEL_ALIAS} ${LLAMACPP_EXTRA_ARGS:-}"
fi

exec uv run python -m app.aux_models up --default qwen3.8-27b-gguf --env-prefix LLAMACPP_ "$@"
