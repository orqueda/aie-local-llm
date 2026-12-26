#!/bin/bash
# Launch vLLM serving nvidia/Nemotron-3.5-Parse as its own document-parsing service on this DGX Spark.
# This is a page-image-to-markdown/OCR vision-language model, much smaller than the embed/rerank pair.
# The port is published on 127.0.0.1 only (see "Running engines safely" in the README). Runs as the
# calling user (not root). HOME=/tmp gives compile/JIT caches a writable place.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "Launching Nemotron-3.5-Parse server from ${repo_root}..."
if [ -f "${repo_root}/.env" ]; then
  echo "Loading ${repo_root}/.env..."
  set -a
  # shellcheck disable=SC1091
  source "${repo_root}/.env"
  set +a
fi

# Needs vLLM 0.33.0+ for this model's /v1/parse endpoint and published benchmarks; the project's other
# engines are pinned to v0.32.0, so this is a separate, newer pin specific to this one service.
NEMOTRON_PARSE_IMAGE=${NEMOTRON_PARSE_IMAGE:-"vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e"}
NEMOTRON_PARSE_MODEL=${NEMOTRON_PARSE_MODEL:-"nvidia/Nemotron-3.5-Parse"}
NEMOTRON_PARSE_PORT=${NEMOTRON_PARSE_PORT:-8012}
NEMOTRON_PARSE_MAX_MODEL_LEN=${NEMOTRON_PARSE_MAX_MODEL_LEN:-16384}
# BF16 weights alone are ~2.5 GB — far smaller than the embed/rerank pair. --gpu-memory-utilization is a
# fraction of this box's *entire* unified memory pool (~121 GiB, confirmed via the server's own startup
# log, even though "nvidia-smi --query-gpu=memory.total" itself reports N/A on this hardware — read
# /proc/meminfo directly instead, see the README's "Memory settings" section) — so a fraction that's sane
# on a normal 24-80 GB dedicated GPU (e.g. 0.15) reserves a wildly oversized KV-cache budget here
# (observed: 17.9 GB). Measured with these defaults: ~3.4 GB at rest, ~4.1 GB under load.
NEMOTRON_PARSE_GPU_MEMORY_UTILIZATION=${NEMOTRON_PARSE_GPU_MEMORY_UTILIZATION:-0.04}
# Speculative decoding with the DFlash2 draft model from the model's own repository (dflash2/): tokens
# drafted per step, up to 32; 0 turns it off. The draft needs a fraction above 0.03 to start.
NEMOTRON_PARSE_DRAFT_TOKENS=${NEMOTRON_PARSE_DRAFT_TOKENS:-16}
NEMOTRON_PARSE_EXTRA_ARGS=${NEMOTRON_PARSE_EXTRA_ARGS:-}

if [ -z "${HF_TOKEN:-}" ]; then
  echo "Warning: HF_TOKEN is not set — Hugging Face downloads will be unauthenticated" \
    "(lower rate limits, slower). Set it with: export HF_TOKEN=hf_xxx" \
    "(https://huggingface.co/docs/hub/en/security-tokens)" >&2
fi

if ! [[ "${NEMOTRON_PARSE_DRAFT_TOKENS}" =~ ^[0-9]+$ ]] || ((10#${NEMOTRON_PARSE_DRAFT_TOKENS} > 32)); then
  echo "NEMOTRON_PARSE_DRAFT_TOKENS must be a number from 0 to 32, got '${NEMOTRON_PARSE_DRAFT_TOKENS}'" >&2
  exit 1
fi

echo "Pulling ${NEMOTRON_PARSE_IMAGE}..."
docker pull "${NEMOTRON_PARSE_IMAGE}"

# vLLM loads the draft model from a local folder, not by repository id, so it must be cached before the
# server starts.
draft_args=()
if ((10#${NEMOTRON_PARSE_DRAFT_TOKENS} > 0)); then
  repo_dir="models--${NEMOTRON_PARSE_MODEL//\//--}"
  cache_dir="${HOME}/.cache/huggingface/hub/${repo_dir}"
  revision="$(cat "${cache_dir}/refs/main" 2>/dev/null || true)"
  if [ -z "${revision}" ] || [ ! -f "${cache_dir}/snapshots/${revision}/dflash2/model.safetensors" ]; then
    echo "Downloading ${NEMOTRON_PARSE_MODEL}, including its draft model..."
    mkdir -p "${HOME}/.cache/huggingface"
    docker run --rm \
      --user "$(id -u):$(id -g)" \
      -e HOME=/tmp \
      -e HF_HOME=/hf-cache \
      -v "${HOME}/.cache/huggingface:/hf-cache" \
      -e HF_TOKEN \
      --entrypoint python3 \
      "${NEMOTRON_PARSE_IMAGE}" \
      -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])' \
      "${NEMOTRON_PARSE_MODEL}"
    revision="$(cat "${cache_dir}/refs/main")"
  fi
  draft_path="/hf-cache/hub/${repo_dir}/snapshots/${revision}/dflash2"
  if [ ! -f "${cache_dir}/snapshots/${revision}/dflash2/model.safetensors" ]; then
    echo "${NEMOTRON_PARSE_MODEL} has no draft model; set NEMOTRON_PARSE_DRAFT_TOKENS=0" >&2
    exit 1
  fi
  draft_args=(--speculative-config
    "{\"method\":\"dflash\",\"model\":\"${draft_path}\",\"num_speculative_tokens\":$((10#${NEMOTRON_PARSE_DRAFT_TOKENS}))}")
fi

echo "Starting container aie-local-llm-nemotron-parse (model ${NEMOTRON_PARSE_MODEL}, port ${NEMOTRON_PARSE_PORT})..."
docker run -d --rm --name aie-local-llm-nemotron-parse \
  --gpus all --ipc=host \
  -p "127.0.0.1:${NEMOTRON_PARSE_PORT}:8000" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e USER="$(id -un)" \
  -e HF_HOME=/hf-cache \
  -v "${HOME}/.cache/huggingface:/hf-cache" \
  -e HF_TOKEN \
  "${NEMOTRON_PARSE_IMAGE}" \
  "${NEMOTRON_PARSE_MODEL}" \
  --trust-remote-code \
  --max-model-len "${NEMOTRON_PARSE_MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${NEMOTRON_PARSE_GPU_MEMORY_UTILIZATION}" \
  --served-model-name "${NEMOTRON_PARSE_MODEL}" \
  "${draft_args[@]}" \
  ${NEMOTRON_PARSE_EXTRA_ARGS}

echo "Nemotron parse server starting on 127.0.0.1:${NEMOTRON_PARSE_PORT} with model ${NEMOTRON_PARSE_MODEL}."
echo "Check readiness with: curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:${NEMOTRON_PARSE_PORT}/health"
docker ps --filter name=^aie-local-llm-nemotron-parse$ --format 'Published ports: {{.Ports}}'
