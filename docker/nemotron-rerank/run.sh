#!/bin/bash
# Serve nvidia/Nemotron-3.5-Rerank (reranking, /classify) on a Unix
# socket; pass --tcp for 127.0.0.1:8011.
# A thin wrapper around the launcher: settings are in config/models.yaml, and the
# NEMOTRON_RERANK_* variables still override them. Arguments are passed on: options, or other
# model names to start instead of rerank-8b.
# Returns once the server answers. Stop it with docker/stop.sh.
#
# A start downloads nothing. Once first: uv run python -m app.aux_models fetch rerank-8b
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec uv run python -m app.aux_models up --default rerank-8b --env-prefix NEMOTRON_RERANK_ "$@"
