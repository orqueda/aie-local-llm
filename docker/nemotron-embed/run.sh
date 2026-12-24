#!/bin/bash
# Launch vLLM serving nvidia/Nemotron-3.5-Embed-8B-BF16 as its own embedding service on this DGX Spark.
# Independent of the chat engine containers (docker/vllm, docker/sglang, ...): its own port, its own
# pinned image, start/stop separately. The port is published on 127.0.0.1 only (see "Running engines
# safely" in the README). Runs as the calling user (not root). HOME=/tmp gives compile/JIT caches a
# writable place.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "Launching Nemotron-3.5-Embed-8B-BF16 server from ${repo_root}..."
if [ -f "${repo_root}/.env" ]; then
  echo "Loading ${repo_root}/.env..."
  set -a
  # shellcheck disable=SC1091
  source "${repo_root}/.env"
  set +a
fi

# Same pinned vLLM build as docker/vllm/run.sh: it already bundles transformers==5.19.0, which
# satisfies this model's documented requirement (transformers>=5.16.1,<5.20.0).
NEMOTRON_EMBED_IMAGE=${NEMOTRON_EMBED_IMAGE:-"vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34"}
NEMOTRON_EMBED_MODEL=${NEMOTRON_EMBED_MODEL:-"nvidia/Nemotron-3.5-Embed-8B-BF16"}
NEMOTRON_EMBED_PORT=${NEMOTRON_EMBED_PORT:-8010}
NEMOTRON_EMBED_MAX_MODEL_LEN=${NEMOTRON_EMBED_MAX_MODEL_LEN:-32768}
# Fraction of the whole unified memory pool reserved for weights plus KV cache (see docker/vllm/run.sh).
# BF16 weights alone are ~16.75 GB; this budgets headroom for batching without reserving the whole box.
# Unlike a generative model, a pooling/embedding model doesn't grow an autoregressive KV cache, so
# measured usage stays near the weight size regardless of this fraction (measured: ~17.1 GB actual).
NEMOTRON_EMBED_GPU_MEMORY_UTILIZATION=${NEMOTRON_EMBED_GPU_MEMORY_UTILIZATION:-0.3}
NEMOTRON_EMBED_EXTRA_ARGS=${NEMOTRON_EMBED_EXTRA_ARGS:-}

if [ -z "${HF_TOKEN:-}" ]; then
  echo "Warning: HF_TOKEN is not set — Hugging Face downloads will be unauthenticated" \
    "(lower rate limits, slower). Set it with: export HF_TOKEN=hf_xxx" \
    "(https://huggingface.co/docs/hub/en/security-tokens)" >&2
fi

echo "Pulling ${NEMOTRON_EMBED_IMAGE}..."
docker pull "${NEMOTRON_EMBED_IMAGE}"

echo "Starting container aie-local-llm-nemotron-embed (model ${NEMOTRON_EMBED_MODEL}, port ${NEMOTRON_EMBED_PORT})..."
docker run -d --rm --name aie-local-llm-nemotron-embed \
  --gpus all --ipc=host \
  -p "127.0.0.1:${NEMOTRON_EMBED_PORT}:8000" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e USER="$(id -un)" \
  -e HF_HOME=/hf-cache \
  -v "${HOME}/.cache/huggingface:/hf-cache" \
  -e HF_TOKEN \
  "${NEMOTRON_EMBED_IMAGE}" \
  "${NEMOTRON_EMBED_MODEL}" \
  --dtype bfloat16 \
  --max-model-len "${NEMOTRON_EMBED_MAX_MODEL_LEN}" \
  --compilation-config '{"compile_mm_encoder":true}' \
  --chat-template-content-format openai \
  --gpu-memory-utilization "${NEMOTRON_EMBED_GPU_MEMORY_UTILIZATION}" \
  --served-model-name "${NEMOTRON_EMBED_MODEL}" \
  ${NEMOTRON_EMBED_EXTRA_ARGS}

echo "Nemotron embed server starting on 127.0.0.1:${NEMOTRON_EMBED_PORT} with model ${NEMOTRON_EMBED_MODEL}."
echo "Check readiness with: curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:${NEMOTRON_EMBED_PORT}/health"
docker ps --filter name=^aie-local-llm-nemotron-embed$ --format 'Published ports: {{.Ports}}'
