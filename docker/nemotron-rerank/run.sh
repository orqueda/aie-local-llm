#!/bin/bash
# Serve nvidia/Nemotron-3.5-Rerank (reranking, /classify) on 127.0.0.1:8011.
# A thin wrapper around the launcher: settings and profiles are in config/aux-models.yaml, and the
# NEMOTRON_RERANK_* variables still override them. Arguments are passed on, for example --profile NAME.
# Returns once the server answers. Stop it with docker/stop.sh.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec uv run python -m app.aux_models up rerank "$@"
