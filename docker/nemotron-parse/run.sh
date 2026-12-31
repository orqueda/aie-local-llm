#!/bin/bash
# Serve nvidia/Nemotron-3.5-Parse (document parsing, chat completions) on a Unix
# socket; pass --tcp for 127.0.0.1:8012.
# A thin wrapper around the launcher: settings are in config/models.yaml, and the
# NEMOTRON_PARSE_* variables still override them. Arguments are passed on: options, or other
# model names to start instead of parse.
# Returns once the server answers. Stop it with docker/stop.sh.
#
# A start downloads nothing. Once first: uv run python -m app.aux_models fetch parse
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec uv run python -m app.aux_models up --default parse --env-prefix NEMOTRON_PARSE_ "$@"
