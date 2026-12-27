#!/bin/bash
# Launch vLLM's OpenAI-compatible server on this DGX Spark.
# The port is published on 127.0.0.1 only (see "Running engines safely" in the README).
# Runs as the calling user (not root), so files the engine writes to the shared Hugging Face
# cache stay owned by you. HOME=/tmp gives compile and JIT caches a writable place.
set -euo pipefail

# Auto-load secrets (e.g. HF_TOKEN) from the repo-root .env, if present; see .env.example.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "Launching vLLM server from ${repo_root}..."
if [ -f "${repo_root}/.env" ]; then
  echo "Loading ${repo_root}/.env..."
  set -a
  # shellcheck disable=SC1091
  source "${repo_root}/.env"
  set +a
fi

# Pinned by digest so results are reproducible; override VLLM_IMAGE to try another build.
VLLM_IMAGE=${VLLM_IMAGE:-"vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34"}
DEFAULT_MODEL="Qwen/Qwen3.5-9B"
VLLM_MODEL=${VLLM_MODEL:-"${DEFAULT_MODEL}"}
VLLM_PORT=${VLLM_PORT:-8000}
VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-4096}
# Fraction of the whole unified memory pool (shared with the CPU and every other service on this
# machine) that vLLM reserves for weights plus KV cache. Size it from your memory budget.
# A fraction of the whole shared memory pool. vLLM sizes its KV cache from it, so a lower value leaves
# room for other services to grow under load.
VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.3}
# Extra flags appended as-is, e.g. VLLM_EXTRA_ARGS="--quantization modelopt_fp4" for an NVFP4 checkpoint.
VLLM_EXTRA_ARGS=${VLLM_EXTRA_ARGS:-}
# Multi-token prediction: off by default. Set to a token count (e.g. 3, vLLM's own recommended
# default for Qwen3.8) to enable; roughly doubled decode throughput in testing, at the cost of
# context (needs max-num-seqs capped well under the model's linear-attention state-cache limit,
# e.g. via VLLM_EXTRA_ARGS="--max-num-seqs 8") — see docs/benchmarking.md.
VLLM_MTP_TOKENS=${VLLM_MTP_TOKENS:-}
if [ -n "${VLLM_MTP_TOKENS}" ]; then
  VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS} --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":${VLLM_MTP_TOKENS}}"
fi

# The default model reasons before it answers, so it starts with its reasoning parser and with thinking off.
# Other models get neither. VLLM_EXTRA_ARGS comes later on the command line, so it can override them.
model_args=()
if [ "${VLLM_MODEL}" = "${DEFAULT_MODEL}" ]; then
  model_args=(--reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking":false}')
fi

if [ -z "${HF_TOKEN:-}" ]; then
  echo "Warning: HF_TOKEN is not set — Hugging Face downloads will be unauthenticated" \
    "(lower rate limits, slower). Set it with: export HF_TOKEN=hf_xxx" \
    "(https://huggingface.co/docs/hub/en/security-tokens)" >&2
fi

echo "Pulling ${VLLM_IMAGE}..."
docker pull "${VLLM_IMAGE}"

echo "Starting container aie-local-llm-vllm (model ${VLLM_MODEL}, port ${VLLM_PORT})..."
docker run -d --rm --name aie-local-llm-vllm \
  --gpus all --ipc=host \
  -p "127.0.0.1:${VLLM_PORT}:8000" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e USER="$(id -un)" \
  -e HF_HOME=/hf-cache \
  -v "${HOME}/.cache/huggingface:/hf-cache" \
  -e HF_TOKEN \
  "${VLLM_IMAGE}" \
  "${VLLM_MODEL}" \
  --dtype bfloat16 \
  --max-model-len "${VLLM_MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
  --served-model-name "${VLLM_MODEL}" \
  "${model_args[@]}" \
  ${VLLM_EXTRA_ARGS}

echo "vLLM starting on 127.0.0.1:${VLLM_PORT} with model ${VLLM_MODEL}."
echo "Check readiness with: curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:${VLLM_PORT}/health"
docker ps --filter name=^aie-local-llm-vllm$ --format 'Published ports: {{.Ports}}'
