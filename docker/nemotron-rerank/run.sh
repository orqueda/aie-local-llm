#!/bin/bash
# Launch vLLM serving nvidia/Nemotron-3.5-Rerank-8B-BF16 as its own reranker service on this DGX Spark.
# Served with --runner pooling + a pooler config, exposing the /classify endpoint — NVIDIA's own model
# card says the generic /score and /rerank endpoints can mishandle this checkpoint's image-placeholder
# tokens, so callers should use /classify instead (see docs/tutorial-3-reranking-model.md).
# The port is published on 127.0.0.1 only (see "Running engines safely" in the README). Runs as the
# calling user (not root). HOME=/tmp gives compile/JIT caches a writable place.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "Launching Nemotron-3.5-Rerank-8B-BF16 server from ${repo_root}..."
if [ -f "${repo_root}/.env" ]; then
  echo "Loading ${repo_root}/.env..."
  set -a
  # shellcheck disable=SC1091
  source "${repo_root}/.env"
  set +a
fi

# Same pinned vLLM build as docker/vllm/run.sh: it already bundles transformers==5.19.0, matching this
# model's documented exact requirement.
NEMOTRON_RERANK_IMAGE=${NEMOTRON_RERANK_IMAGE:-"vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34"}
NEMOTRON_RERANK_MODEL=${NEMOTRON_RERANK_MODEL:-"nvidia/Nemotron-3.5-Rerank-8B-BF16"}
NEMOTRON_RERANK_PORT=${NEMOTRON_RERANK_PORT:-8011}
NEMOTRON_RERANK_MAX_MODEL_LEN=${NEMOTRON_RERANK_MAX_MODEL_LEN:-32768}
# BF16 weights alone are ~16.75 GB; this budgets headroom for batching without reserving the whole box.
# Unlike a generative model, this pooling/classify model doesn't grow an autoregressive KV cache, so
# measured usage stays near the weight size regardless of this fraction (measured: ~17.1 GB actual).
NEMOTRON_RERANK_GPU_MEMORY_UTILIZATION=${NEMOTRON_RERANK_GPU_MEMORY_UTILIZATION:-0.3}
NEMOTRON_RERANK_EXTRA_ARGS=${NEMOTRON_RERANK_EXTRA_ARGS:-}

if [ -z "${HF_TOKEN:-}" ]; then
  echo "Warning: HF_TOKEN is not set — Hugging Face downloads will be unauthenticated" \
    "(lower rate limits, slower). Set it with: export HF_TOKEN=hf_xxx" \
    "(https://huggingface.co/docs/hub/en/security-tokens)" >&2
fi

# The model's chat template isn't bundled in a form --chat-template-content-format can use directly;
# NVIDIA's own serving instructions generate a standalone Jinja file from the tokenizer first. Generate
# it once (cached under this directory) using the same pinned image, so the template always matches the
# transformers version that will actually serve the model.
template_dir="${repo_root}/docker/nemotron-rerank/.generated"
template_file="${template_dir}/reranker_chat_template.jinja"
mkdir -p "${template_dir}"
if [ ! -s "${template_file}" ]; then
  echo "Generating chat template for ${NEMOTRON_RERANK_MODEL}..."
  docker run --rm \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e HF_HOME=/hf-cache \
    -v "${HOME}/.cache/huggingface:/hf-cache" \
    -v "${template_dir}:/out" \
    -e HF_TOKEN \
    --entrypoint python3 \
    "${NEMOTRON_RERANK_IMAGE}" \
    -c "
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('${NEMOTRON_RERANK_MODEL}')
with open('/out/reranker_chat_template.jinja', 'w') as f:
    f.write(tok.chat_template)
"
fi

echo "Pulling ${NEMOTRON_RERANK_IMAGE}..."
docker pull "${NEMOTRON_RERANK_IMAGE}"

echo "Starting container aie-local-llm-nemotron-rerank (model ${NEMOTRON_RERANK_MODEL}, port ${NEMOTRON_RERANK_PORT})..."
docker run -d --rm --name aie-local-llm-nemotron-rerank \
  --gpus all --ipc=host \
  -p "127.0.0.1:${NEMOTRON_RERANK_PORT}:8000" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e USER="$(id -un)" \
  -e HF_HOME=/hf-cache \
  -v "${HOME}/.cache/huggingface:/hf-cache" \
  -v "${template_dir}:/templates:ro" \
  -e HF_TOKEN \
  "${NEMOTRON_RERANK_IMAGE}" \
  "${NEMOTRON_RERANK_MODEL}" \
  --served-model-name "${NEMOTRON_RERANK_MODEL}" \
  --runner pooling \
  --dtype bfloat16 \
  --max-model-len "${NEMOTRON_RERANK_MAX_MODEL_LEN}" \
  --compilation-config '{"compile_mm_encoder":true}' \
  --limit-mm-per-prompt '{"image":1}' \
  --pooler-config '{"seq_pooling_type":"MEAN","use_activation":false}' \
  --chat-template /templates/reranker_chat_template.jinja \
  --chat-template-content-format openai \
  --gpu-memory-utilization "${NEMOTRON_RERANK_GPU_MEMORY_UTILIZATION}" \
  ${NEMOTRON_RERANK_EXTRA_ARGS}

echo "Nemotron rerank server starting on 127.0.0.1:${NEMOTRON_RERANK_PORT} with model ${NEMOTRON_RERANK_MODEL}."
echo "Check readiness with: curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:${NEMOTRON_RERANK_PORT}/health"
docker ps --filter name=^aie-local-llm-nemotron-rerank$ --format 'Published ports: {{.Ports}}'
