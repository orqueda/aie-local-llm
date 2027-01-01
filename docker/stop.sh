#!/bin/bash
# Stop and remove every aie-local-llm model container, sidecars and stopped servers included.
set -euo pipefail

names=$(docker ps -a --filter 'name=^aie-local-llm-' --format '{{.Names}}')
if [ -z "${names}" ]; then
  echo "No aie-local-llm containers were running."
  exit 0
fi
for name in ${names}; do
  echo "Stopping ${name}..."
  docker stop "${name}" >/dev/null
  docker rm -f "${name}" >/dev/null
done
