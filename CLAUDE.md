# aie-local-llm

Serve open-weight models locally on an NVIDIA DGX Spark (aarch64, unified GPU/CPU memory) and expose them through a single OpenAI-compatible endpoint. Inference engines (vLLM, SGLang, LMCache-accelerated vLLM) each run in their own container. The FastAPI gateway in `app/` runs no engine: it is an HTTP client to them (and, when a request asks and the model allows it, starts them through the launcher): one OpenAI-compatible address for chat, decision, embedding, reranking and document-parsing models, each in its own container, on its own port or Unix socket. Each request goes to one model — this repo only hosts them, it doesn't orchestrate retrieval or any other pipeline across them.

> **This file is public.** Keep it free of roadmap, customer, employer, and internal design details.

## Tech stack

- Python 3.13, with dependencies and environments managed by **uv** (`uv.lock` is committed)
- FastAPI gateway (`app/`), Streamlit test UI (`ui/`)
- Engines in Docker: started by the launcher in `app/aux_models/`, from the Compose templates in `app/aux_models/templates/`; `docker/<engine>/run.sh` scripts wrap it
- What each model runs is recorded in `tests/unit/expected_compose/`; after an intended change, rewrite with `UPDATE_EXPECTED=1 uv run pytest tests/unit/test_compose.py` and read the diff
- Pydantic models for configuration and for the API's request and response shapes
- Configuration in YAML under `config/` (`models.yaml`). Never hard-code a model, engine URL, or port in code.

## Commands

```bash
uv sync                                   # install dependencies
uv run pytest tests/unit                  # unit tests
uv run pytest tests/contract              # API contract tests (separate suite)
uv run ruff check . && uv run ruff format --check .   # lint and format check
uv run mypy .                                         # static types (strict; see [tool.mypy])
uv run python -m app                                  # gateway (address in config/models.yaml)
uv run streamlit run ui/app.py --server.address 127.0.0.1 --server.port 8502
uv run python -m app.aux_models fetch NAME  # download what a model needs; starts nothing
uv run python -m app.aux_models up NAME   # start a model if it fits (list, check, status, down)
bash docker/vllm/run.sh                   # or docker/sglang/run.sh, docker/vllm-lmcache/run.sh
bash docker/stop.sh                       # stop every running model
docker compose -f docker/observability/compose.yml up -d   # trace viewer, Prometheus, Grafana (docs/observability.md)
```

Contract (API) tests live apart from unit tests and are run separately. Tests must not need a GPU, a running engine, or network access; fake the engine client.

## Conventions

- Every change ships with tests, passes lint and type checks, and updates docs (`README.md`, `docs/`) when behavior or commands change.
- Validate all API inputs and outputs with Pydantic models; keep the gateway OpenAI-compatible.
- Configuration lives in YAML in `config/`; ports and memory settings are configurable through environment variables or config, never fixed in code.
- Secrets (for example `HF_TOKEN`) live in `.env` files or the shell environment and are never committed, printed, or written to other files. Keep a `.env.example` with placeholder values only.
- Keep changes small and focused. Run tests and linters before committing.

## Running engines safely

This host can be on a shared network, so local services must not be reachable from it.

- **Publish ports on loopback only.** Write every port mapping with an explicit host address: `127.0.0.1:${PORT}:8000`, never `${PORT}:8000`. Docker's daemon-wide default bind address applies only to its default bridge network. Docker Compose creates its own network, so a mapping without a host address publishes on all interfaces.
- After starting any container, check `docker ps --format '{{.Names}} {{.Ports}}'`. If anything shows `0.0.0.0` or `[::]`, stop it and fix the mapping. A server listening on `0.0.0.0` *inside* the container is fine when the host side is bound to `127.0.0.1`.
- Do not use `--host 0.0.0.0` for the gateway, and run Streamlit with `--server.address 127.0.0.1`.
- **Ports in use on this host:** other local services here already use 8123, 9000 and 54322, so don't run the gateway on 9000. Check `ss -ltn` before choosing a port.
- **Pin images** to an exact tag or digest (no `latest`), so benchmarks are reproducible.
- **Memory is shared.** The GPU and CPU share one memory pool, and other services run on the same machine. Set `--gpu-memory-utilization` (or the engine's equivalent) deliberately, and record the value with any measurement.
- Model downloads are large. Check free disk space first, and reuse the shared Hugging Face cache (`~/.cache/huggingface`).
- Stop the engines you started when you're done.

## Public-repo hygiene

This repository is public. Treat everything you write into it as published.

- Do not put any of the following in tracked files (code, comments, docstrings, docs, README, test fixtures, commit messages, PR or issue text): roadmap or unreleased plans, customer names or data, employer names, internal design rationale, or details of other private projects that use this service.
- Test data and benchmark prompts must be synthetic. Never commit real logs, traces, or documents from a customer or employer.
- `.internal/`, `CLAUDE.local.md` and `prompts.md` are gitignored. Never stage them, never use `git add -f` on them, and never remove their ignore rules.
- Write comments and docs in generic technical terms: what the code does and how to use it.
- If you need planning context and `CLAUDE.local.md` is not present, ask the user rather than guessing.

## Git workflow

- Do not commit or push without the user's review. Leave changes uncommitted, run the checks, and summarize the diff.
- Work on `main` unless the user names a branch. The user pushes.
