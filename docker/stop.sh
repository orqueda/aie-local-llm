#!/bin/bash
# Stop every running aie-local-llm model container.
set -euo pipefail

names=$(docker ps --filter 'name=^aie-local-llm-' --format '{{.Names}}')
if [ -z "${names}" ]; then
  echo "No aie-local-llm containers were running."
  exit 0
fi
for name in ${names}; do
  echo "Stopping ${name}..."
  docker stop "${name}" >/dev/null
done
