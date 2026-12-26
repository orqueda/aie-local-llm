#!/bin/bash
# Serve nvidia/Nemotron-3.5-Parse (document parsing, chat completions) on 127.0.0.1:8012.
# A thin wrapper around the launcher: settings and profiles are in config/aux-models.yaml, and the
# NEMOTRON_PARSE_* variables still override them. Arguments are passed on, for example --profile NAME.
# Returns once the server answers. Stop it with docker/stop.sh.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec uv run python -m app.aux_models up parse "$@"
