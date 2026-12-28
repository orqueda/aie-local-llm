# AI Engineering - Running Local Models on NVIDIA DGX Spark

A local-model hosting gateway for this DGX Spark. It runs LLM inference via **vLLM**, **SGLang**,
**LMCache**-accelerated vLLM, or the **llama.cpp** server (each in its own Docker container, exposing an
OpenAI-compatible API), and re-exposes the active one as a single OpenAI-compatible
`/v1/chat/completions` endpoint — so it can be used as a drop-in local LLM provider for any application
that already speaks the OpenAI API. Other models (an embedder, a reranker, a document-parsing model) can
be hosted the same way, each in its own container on its own port; this repo only hosts them; a separate
application calls them directly to build whatever retrieval/RAG pipeline it needs.

New to this box? Start with the tutorials:

- [Tutorial 1: Run a local LLM](docs/tutorial-1-run-a-local-llm.md) — serve `Qwen/Qwen3.5-9B` through
  vLLM and talk to it via the gateway. Shortest path to a working endpoint.
- [Tutorial 2: Serve an embedding model](docs/tutorial-2-embedding-model.md) — host
  `Nemotron-3.5-Embed-8B` and request a vector from it directly.
- [Tutorial 3: Serve a reranking model](docs/tutorial-3-reranking-model.md) — host
  `Nemotron-3.5-Rerank-8B` and score a query/document pair.
- [Tutorial 4: Serve a document-parsing model](docs/tutorial-4-document-parsing-model.md) — host
  `Nemotron-3.5-Parse` and parse a page image to text.
- [Tutorial 5: Run everything together](docs/tutorial-5-run-everything-together.md) — launch the LLM,
  embedder, reranker, and parser at once, and budget the shared memory pool across them.

## Why OpenAI-compatible?

Most LLM client libraries and frameworks support pointing at a custom `base_url` for an
"OpenAI-compatible" provider. Pointing that setting at this service's `/v1` makes it a local-model
backend for that application with **no code changes on the application side**, e.g.:

```python
from openai import OpenAI

client = OpenAI(base_url="http://<this-host>:9100/v1", api_key="not-needed")
```

## Architecture

- **Engines** (`docker/`): vLLM, SGLang, LMCache-accelerated vLLM and llama.cpp each run as their own Docker
  container. This app never runs GPU inference in-process — it's purely an HTTP client to whichever
  engine is configured as `active` in `config/engines.yaml`.
- **Gateway** (`app/`): FastAPI app. `app/services/engines/` talks to the active engine over the OpenAI
  chat completions API. `app/services/chat/` wraps that for the gateway's own `/v1/chat/completions`.
- **Other hosted models** (`docker/nemotron-*`): an embedder, a reranker and a document-parsing model,
  each served as its own vLLM container — see "Hosting other models" below. This gateway doesn't call
  them; a separate application does.
- **UI** (`ui/`): a small Streamlit app for manually testing chat completions.

See `config/engines.yaml` for all tunables.

## Running an engine

Set `HF_TOKEN` first so the engine's Hugging Face downloads are authenticated (higher rate limits,
faster downloads, required for gated models). Copy `.env.example` to `.env` and fill in `HF_TOKEN`
there (never export a token directly on the command line, where it would land in shell history);
each `docker/*/run.sh` script loads the repo-root `.env` itself before launching its container:

```bash
[ -f .env ] || cp .env.example .env   # keeps an existing .env
# edit .env and set HF_TOKEN=hf_xxx  # https://huggingface.co/docs/hub/en/security-tokens
```

Each script pulls/launches its container and prints a readiness check. `docker/vllm/run.sh` defaults to
`Qwen/Qwen3.5-9B`, the model `config/engines.yaml` enables (about 19 GB, downloaded on the first start).
For this model the script adds its reasoning parser and turns thinking off, so it answers directly
([Tutorial 1](docs/tutorial-1-run-a-local-llm.md) shows how to turn it on). The vLLM+LMCache and SGLang scripts default to
`Qwen/Qwen2.5-3B-Instruct`. Override with `VLLM_MODEL`/`SGLANG_MODEL`.
Each example below runs the engine, polls its own stated health check until it answers, confirms the
port is loopback-only, then stops it — copy-paste one at a time (`docker/stop.sh` is safe to call even if
nothing is running, so you don't need to track what's up before moving to the next engine).

**vLLM** (`127.0.0.1:8000`):

```bash
bash docker/vllm/run.sh
start_time=$(date +%s)
until curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health | grep -q 200; do
  echo "[$(( $(date +%s) - start_time ))s] Waiting for vLLM on 127.0.0.1:8000 (first start compiles" \
    "kernels and captures CUDA graphs, can take several minutes; see detailed progress with:" \
    "docker logs -f aie-local-llm-vllm)..."
  sleep 5
done
echo "vLLM is healthy after $(( $(date +%s) - start_time ))s."
docker ps --format '{{.Names}} {{.Ports}}'   # confirm 127.0.0.1:8000, not 0.0.0.0
curl http://127.0.0.1:8000/v1/models
```
- Stop the system:
```bash
bash docker/stop.sh
```

**vLLM + LMCache** (`127.0.0.1:8001`) — same image, with the LMCache KV-cache connector enabled:

```bash
bash docker/vllm-lmcache/run.sh
start_time=$(date +%s)
until curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8001/health | grep -q 200; do
  echo "[$(( $(date +%s) - start_time ))s] Waiting for vLLM+LMCache on 127.0.0.1:8001 (first start" \
    "compiles kernels and captures CUDA graphs, can take several minutes; see detailed progress with:" \
    "docker logs -f aie-local-llm-vllm-lmcache)..."
  sleep 5
done
echo "vLLM+LMCache is healthy after $(( $(date +%s) - start_time ))s."
docker ps --format '{{.Names}} {{.Ports}}'   # confirm 127.0.0.1:8001, not 0.0.0.0
curl http://127.0.0.1:8001/v1/models
```
- Stop the system:
```bash
bash docker/stop.sh
```

**SGLang** (`127.0.0.1:30000`):

```bash
bash docker/sglang/run.sh
start_time=$(date +%s)
until curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:30000/health | grep -q 200; do
  echo "[$(( $(date +%s) - start_time ))s] Waiting for SGLang on 127.0.0.1:30000 (first start compiles" \
    "kernels and captures CUDA graphs, can take several minutes; see detailed progress with:" \
    "docker logs -f aie-local-llm-sglang)..."
  sleep 5
done
echo "SGLang is healthy after $(( $(date +%s) - start_time ))s."
docker ps --format '{{.Names}} {{.Ports}}'   # confirm 127.0.0.1:30000, not 0.0.0.0
curl http://127.0.0.1:30000/v1/models
```
- Stop the system:
```bash
bash docker/stop.sh
```

**llama.cpp** (`127.0.0.1:8002`) — serves a GGUF file instead of a Hugging Face model id, so download one
first (a small model keeps this quick; swap in whatever `LLAMACPP_HF_REPO`/`LLAMACPP_HF_FILE` you actually
want to run):

```bash
uvx --from 'huggingface_hub[cli]' hf download Qwen/Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf

LLAMACPP_HF_REPO=Qwen/Qwen2.5-3B-Instruct-GGUF LLAMACPP_HF_FILE=qwen2.5-3b-instruct-q4_k_m.gguf \
  bash docker/llamacpp/run.sh
start_time=$(date +%s)
until curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8002/health | grep -q 200; do
  echo "[$(( $(date +%s) - start_time ))s] Waiting for llama.cpp on 127.0.0.1:8002 (loading the GGUF" \
    "into GPU memory; see detailed progress with: docker logs -f aie-local-llm-llamacpp)..."
  sleep 5
done
echo "llama.cpp is healthy after $(( $(date +%s) - start_time ))s."
docker ps --format '{{.Names}} {{.Ports}}'   # confirm 127.0.0.1:8002, not 0.0.0.0
curl http://127.0.0.1:8002/v1/models
```
- Stop the system:
```bash
bash docker/stop.sh
```

### Running via Compose profiles

vLLM, vLLM+LMCache and SGLang can each be run as a Compose profile instead of their `run.sh` script;
pick the engine with `--profile`:

```bash
cd docker
docker compose --profile vllm up            # vLLM,         127.0.0.1:8000
docker compose --profile vllm-lmcache up    # vLLM+LMCache, 127.0.0.1:8001
docker compose --profile sglang up          # SGLang,       127.0.0.1:30000
```

llama.cpp has no Compose profile: it needs a GGUF file already resolved from the Hugging Face cache
before it can start (see the `docker/llamacpp/run.sh` example above, which checks for the file and
tells you how to download it), so run it with that script directly.

Pass your own user/group IDs so files written to the shared cache stay owned by you, same as the
scripts: `UID=$(id -u) GID=$(id -g) docker compose --profile vllm up`. Unlike `run.sh` (which starts
the container detached), `docker compose up` runs in the foreground — stop it with Ctrl-C, then

```bash
docker compose --profile vllm down          # vLLM,
docker compose --profile vllm-lmcache down  # vLLM+LMCache,
docker compose --profile sglang down        # SGLang,
```
to remove the container.

Only one engine needs to be running at a time; set `active` in `config/engines.yaml` to match, or edit
`base_url`/`model`/`enabled` for any entry.

Every image is pinned to an exact tag and digest in its script (`VLLM_IMAGE`, `SGLANG_IMAGE`,
`LLAMACPP_IMAGE`, ...), so measurements are reproducible; override the variable to try another build.
Ports, context length and memory settings are environment variables too; see the top of each script.

### Memory settings

DGX Spark's CPU and GPU share one memory pool, so `--gpu-memory-utilization` (vLLM) and
`--mem-fraction-static` (SGLang) are fractions of the **whole machine's** memory, not of a separate GPU.
The vLLM script defaults to `0.3` and the SGLang and LMCache scripts to `0.4`, which leaves room for other
services; raise it only when nothing else needs the memory. llama.cpp allocates its KV cache up front from
`LLAMACPP_CTX_SIZE`. Note that `docker stats` does not show memory a container allocates on the GPU, and `nvidia-smi --query-gpu=memory.total` reports
`N/A` on this unified-memory hardware. For how much a specific running container is using,
`nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` attributes usage per
process. For the box's real total/used at a glance (including non-GPU usage), read `/proc/meminfo`
directly:

```bash
watch -n1 "awk '/MemTotal/{t=\$2}/MemAvailable/{a=\$2}END{printf \"Used: %.1f GB / %.1f GB\n\",(t-a)/1048576,t/1048576}' /proc/meminfo"
```

The same applies to any other model hosted this way — see "Hosting other models" below.

### Hosting other models

Three more models (an embedder, a reranker, a document parser) each run as their own vLLM container on
their own loopback port, independent of the chat engine and of each other. Nothing in this gateway calls
them; call their endpoints directly from whatever application needs them.

```bash
uv run python -m app.aux_models up embed                    # or rerank, parse, all
uv run python -m app.aux_models up embed --profile quality  # another checkpoint
uv run python -m app.aux_models status                      # model, address, state, GPU memory
uv run python -m app.aux_models down all                    # stops only what this tool started
uv run python -m app.aux_models profiles
```

`up` returns when the service answers. Images, checkpoints, pinned revisions, ports and memory fractions
are in `config/aux-models.yaml`; `docker/nemotron-{embed,rerank,parse}/run.sh` start the same services
and still accept the `NEMOTRON_*` variables. See [Auxiliary services](docs/aux-services.md) for what a
client must send.
Each has its own tutorial with a worked request/response:
[embedder](docs/tutorial-2-embedding-model.md), [reranker](docs/tutorial-3-reranking-model.md),
[parser](docs/tutorial-4-document-parsing-model.md). The embedder and reranker also come as smaller and
4-bit checkpoints, compared in [Benchmarking](docs/benchmarking.md#smaller-and-quantized-checkpoints).

The same launcher starts a chat model that runs alone: `openai/gpt-oss-120b`, the lighter
`nvidia/Gemma-4-26B-A4B-NVFP4`, or `nvidia/Qwen3.8-27B-NVFP4` for long prompts. Stop the other services
first; `up all` leaves it out. See
[Chat models that run alone](docs/large-chat-model.md).

```bash
bash docker/stop.sh                          # stop the other services
uv run python -m app.aux_models up chat      # gpt-oss-120b; first start downloads 65 GB
uv run python -m app.aux_models up chat --profile gemma-4-26b   # or Gemma, about 19 GB
uv run python -m app.aux_models up chat --profile qwen3.8-27b   # or Qwen3.8, about 22 GB
uv run python -m app.aux_models down chat
```

Watch `--gpu-memory-utilization` when serving a small model this way: it's a fraction of this machine's
*entire* unified memory pool, not of the model's own footprint, so a value that's reasonable for a
large model can reserve a KV-cache budget many times a small model's own weight size. Tune it down
(`docker/nemotron-parse/run.sh`'s default is much lower than the chat-engine scripts') and check the
actual result with `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` rather
than assuming the flag's fraction maps linearly to a model's size. The fraction only sizes the KV cache: the
embedder and reranker have none, so it does not limit their memory (see
[Tutorial 5](docs/tutorial-5-run-everything-together.md#2-check-the-real-memory-budget)).

### Running engines safely

- Every script and Compose profile publishes its port on `127.0.0.1` only. Docker's daemon-wide default
  bind address does not apply to the networks Compose creates, so a mapping without a host address would
  publish on all interfaces. After starting anything, check
  `docker ps --format '{{.Names}} {{.Ports}}'` for `0.0.0.0` or `[::]`.
- `HF_TOKEN` is passed to containers by name (`-e HF_TOKEN`), so its value does not appear in the
  `docker run` command line.
- Engines run as your user (`--user $(id -u):$(id -g)`), not root, so files they write to the shared
  Hugging Face cache stay owned by you. The cache is mounted at `/hf-cache` (`HF_HOME`), and `HOME=/tmp`
  gives compile and JIT caches a writable place. With Compose, pass your IDs:
  `UID=$(id -u) GID=$(id -g) docker compose --profile vllm up` (the default is 1000:1000).
- If earlier root-run containers left root-owned files in the cache, engines log harmless "Permission
  denied ... tree cache" warnings; fix ownership once with
  `sudo chown -R "$(id -u):$(id -g)" ~/.cache/huggingface`.

## Running the gateway

```bash
uv sync
uv run uvicorn app.main:app --port 9100
```

Any free port works (check with `ss -ltn`); the examples use 9100 because 9000 is often taken by other
local services (for example, ClickHouse's native protocol). uvicorn binds `127.0.0.1` by default.

```bash
curl http://127.0.0.1:9100/health
curl http://127.0.0.1:9100/v1/models
curl -X POST http://127.0.0.1:9100/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3.5-9B", "messages": [{"role": "user", "content": "hi"}]}'
```

## Running the UI

```bash
uv sync --extra ui
uv run streamlit run ui/app.py --server.address 127.0.0.1 --server.port 8502
```

Open `http://127.0.0.1:8502`. The UI talks to `http://127.0.0.1:9100` by default; point it at a different
API with `API_BASE_URL=http://host:port`.

## Benchmarking an engine

`bench/serve_bench.py` measures any OpenAI-compatible engine: load time, decode tokens/s (one stream and
concurrent streams), prefill throughput and time to first token for long prompts, tool calling, and
JSON-schema structured output. Prompts are synthetic and seeded. See
[docs/benchmarking.md](docs/benchmarking.md) for the full workflow and the latest results on this machine.

It benchmarks an engine that's already running — `run` makes real HTTP requests to `--base-url` and
does not start one for you. Start the engine first and wait for it to answer (`wait` polls `/models`
and prints the load time), or every test in `run` fails with `"error": "Connection error."`:

```bash
bash docker/vllm/run.sh
uv run python bench/serve_bench.py wait --base-url http://127.0.0.1:8000/v1

uv run python bench/serve_bench.py run --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3.5-9B --label vllm-9b --tests decode,concurrency,json
```

- Stop the system:
```bash
bash docker/stop.sh
```

This restricts `--tests` to the three that pass against the quickstart's default launch settings.
`prefill`'s default `--prefill-lengths` (8192, 32768) exceed `docker/vllm/run.sh`'s default
`VLLM_MAX_MODEL_LEN=4096`, and `tools` needs the engine started with `--enable-auto-tool-choice` and a
`--tool-call-parser` for the model (via `VLLM_EXTRA_ARGS`); see
[docs/benchmarking.md](docs/benchmarking.md)'s workflow for a real run with all five tests.

`bench/aux_bench.py` benchmarks the embedder, reranker, and parser the same way — see
[docs/benchmarking.md](docs/benchmarking.md#benchmarking-the-embedder-reranker-and-parser).

## Running the tests

```bash
uv run pytest
```

No GPU, Docker, or network access required — the engine is replaced with a deterministic fake
(`app/services/engines/fake.py`) via FastAPI's `dependency_overrides` in `tests/conftest.py`.
