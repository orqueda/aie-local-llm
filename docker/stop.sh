#!/bin/bash
# Stop any running aie-local-llm engine containers.
set -euo pipefail

echo "Checking for running aie-local-llm engine containers..."
stopped_any=false
for name in aie-local-llm-vllm aie-local-llm-vllm-lmcache aie-local-llm-sglang aie-local-llm-llamacpp \
  aie-local-llm-nemotron-embed aie-local-llm-nemotron-rerank aie-local-llm-nemotron-parse; do
  if docker ps -q --filter "name=^${name}$" | grep -q .; then
    echo "Stopping ${name}..."
    docker stop "${name}" >/dev/null
    stopped_any=true
  fi
done
# Other profiles of the auxiliary models run under their own names; the launcher labels them all.
for name in $(docker ps --filter label=aie-local-llm.aux --format '{{.Names}}'); do
  echo "Stopping ${name}..."
  docker stop "${name}" >/dev/null
  stopped_any=true
done
if [ "${stopped_any}" = false ]; then
  echo "No aie-local-llm containers were running."
fi
