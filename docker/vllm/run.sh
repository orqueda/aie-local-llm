#!/bin/bash
# Start the default chat model on vLLM. A wrapper around the launcher, which checks that the model fits in
# memory and returns once it answers. Models are in config/models.yaml. The default has no network and
# listens on a Unix socket: call it through the gateway, or pass --tcp for 127.0.0.1:8000.
#
# VLLM_MODEL picks another model (one that is not in the file also needs VLLM_GPU_MEMORY_UTILIZATION or
# --memory GIB). VLLM_PORT, VLLM_MAX_MODEL_LEN, VLLM_GPU_MEMORY_UTILIZATION, VLLM_IMAGE and VLLM_EXTRA_ARGS
# override the file. Arguments are passed on: launcher options, or other model names.
#
# A start downloads nothing. Once first: uv run python -m app.aux_models fetch qwen3.5-9b
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# Variables in the repository's .env (see .env.example) apply here as well.
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

# Multi-token prediction: off by default. Set to a token count (e.g. 3, vLLM's own recommended default
# for Qwen3.8) to enable; it roughly doubled decode throughput in testing, at the cost of context (needs
# --max-num-seqs capped, e.g. VLLM_EXTRA_ARGS="--max-num-seqs 8"). See docs/benchmarking.md.
if [ -n "${VLLM_MTP_TOKENS:-}" ]; then
  export VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-} --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":${VLLM_MTP_TOKENS}}"
fi

exec uv run python -m app.aux_models up --default qwen3.5-9b --env-prefix VLLM_ "$@"
