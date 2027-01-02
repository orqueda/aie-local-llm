# AI Engineering - Running Local Models on NVIDIA DGX Spark

A local-model hosting gateway for this DGX Spark. It runs inference via **vLLM**, **SGLang**,
**LMCache**-accelerated vLLM, or the **llama.cpp** server (each model in its own Docker container, exposing
an HTTP API), and serves all of them from one OpenAI-compatible address: chat, typed decisions, embeddings,
reranking and document parsing — so it can be used as a drop-in local model provider for any application
that already speaks the OpenAI API. It hosts models; it does not orchestrate a retrieval or other pipeline
across them.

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

- **Catalogue** (`config/models.yaml`): every model this repository can start or route to, with its image,
  port or socket, context length and memory needs.
- **Launcher** (`app/aux_models/`): starts, checks and stops the model containers. Any mix of models may
  run at once, as long as it fits in memory.
- **Engines**: vLLM, SGLang, LMCache-accelerated vLLM and llama.cpp each run as their own Docker container.
  This app never runs GPU inference in-process — it talks to the engines over HTTP.
- **Gateway** (`app/`): FastAPI app. It looks up the request's `model` (an alias, a catalogue name or a model
  id), forwards the request to that model's server, and reports what is running. A request can have a stopped
  model started for it, where the model allows it. See [The gateway](docs/gateway.md).
- **Traces and metrics** (optional): the gateway exports OpenTelemetry spans and serves Prometheus
  metrics; `docker/observability/` runs a trace viewer, Prometheus and Grafana. See
  [Traces and metrics](docs/observability.md).
- **UI** (`ui/`): a small Streamlit app for manually testing chat and decision models.

## Running models

Set `HF_TOKEN` first so Hugging Face downloads are authenticated (higher rate limits, faster downloads,
required for gated models). Copy `.env.example` to `.env` and fill in `HF_TOKEN` there (never export a
token directly on the command line, where it would land in shell history); the launcher loads the
repo-root `.env` itself. Only downloading uses the token: model servers are not given it.

```bash
[ -f .env ] || cp .env.example .env   # keeps an existing .env
# edit .env and set HF_TOKEN=hf_xxx  # https://huggingface.co/docs/hub/en/security-tokens
```

```bash
uv run python -m app.aux_models list                      # the models in config/models.yaml
uv run python -m app.aux_models fetch qwen3.5-9b embed-8b # download what they need, once
uv run python -m app.aux_models check qwen3.5-9b embed-8b # would these fit now?
uv run python -m app.aux_models up qwen3.5-9b embed-8b    # start them, one after the other
uv run python -m app.aux_models status                    # model, address, state, GPU memory
uv run python -m app.aux_models down embed-8b             # or: down all
bash docker/stop.sh                                       # the same as down all
```

Each model's containers are described by a Compose file, so Docker needs its Compose plugin, version 2.30
or later.

`up` returns when each model answers. A start takes a few minutes, longer the first time because kernels
are compiled; follow it with `docker logs -f aie-local-llm-<name>`. If it takes longer than `--timeout`
(600 seconds), the container keeps starting: `uv run python -m app.aux_models wait <name>` resumes waiting.

### Downloading and upgrading

`fetch NAME...` is the only step that downloads. It pulls the engine image and gets the weights at the
revision in `config/models.yaml`, with whatever else the model needs: a draft model, an adapter's base
model, extra files, the reranker's chat template. It starts nothing. It refuses if the model files would
not fit on the disk (images are not counted), and `--dry-run` only says what is missing and how large.

`up` downloads nothing: it refuses a model that is not all on this machine and prints the `fetch` command,
with `--model`, `--revision` or `--image` where a variable changed them.
Every server therefore runs with Hugging Face access turned off (`HF_HUB_OFFLINE=1`).

To upgrade a model, change its `image` or `revision` in `config/models.yaml`, then:

```bash
uv run python -m app.aux_models fetch embed-8b   # beside the old version; what is running keeps running
uv run python -m app.aux_models down embed-8b
uv run python -m app.aux_models up embed-8b
```

Nothing is removed for you, since the Hugging Face cache is often shared. `fetch` lists cached revisions of
a model that no entry pins, with the command to remove them; remove an old image with `docker image rm`.
Don't use `hf cache prune` on this cache: a pinned revision has no branch pointing at it, so `prune` takes
it for unused.

### Will it fit?

Before every start the launcher works out how much memory is left:

    free = available now − what running and loading models have yet to take − queued models − reserve

A model that needs more than that is refused, with the ways out: the smallest set of models to stop, a
lower `--memory` (in GiB) where the model has a known lower bound, or `--force` to start anyway.

```text
$ uv run python -m app.aux_models check qwen3.5-9b embed-8b parse
available now                 114.8
- still due                     0.0
- queued                        0.0
- reserve                       8.0
= free for a new model        106.8

qwen3.5-9b embed-8b parse need 79.9 GiB (64.9 GPU + 15 host): fits.
```

Models load one at a time: a second `up` waits for its turn (`--queue-timeout` sets for how long), then
checks the memory again. The figures per model are in `config/models.yaml`; several are estimates, marked
as such there. Some memory is only taken under load (see [Memory settings](#memory-settings)), so a model
that fits is not a guarantee against running out.

Other options of `up`: `--max-model-len` (longest request, in tokens), `--port`, `--model` (another
checkpoint with the same kind of server), `--text-only` (embedder and reranker without image input) and
`--no-wait`. A model that is not in the file needs `--memory`.

### Chat engines

Each script starts one default model through the same launcher, and returns once it
answers. All four can run at once if they fit.

| Script | Default model (name in the catalogue) | Address |
|---|---|---|
| `docker/vllm/run.sh` | `Qwen/Qwen3.5-9B` (`qwen3.5-9b`) | a [Unix socket](#servers-without-a-network); `127.0.0.1:8000` with `--tcp` |
| `docker/vllm-lmcache/run.sh` | `Qwen/Qwen2.5-3B-Instruct` (`qwen2.5-3b-lmcache`) | a Unix socket; `127.0.0.1:8001` with `--tcp` |
| `docker/sglang/run.sh` | `Qwen/Qwen2.5-3B-Instruct` (`qwen2.5-3b-sglang`) | a Unix socket; `127.0.0.1:30000` with `--tcp` |
| `docker/llamacpp/run.sh` | Qwen3.8-27B, 8-bit GGUF (`qwen3.8-27b-gguf`) | a Unix socket; `127.0.0.1:8002` with `--tcp` |

`qwen2.5-3b-lmcache` also keeps its KV cache in host memory, in an LMCache server: a second container
(`aie-local-llm-qwen2.5-3b-lmcache-cache`) from the same image, in the model's network namespace and reachable
only from there. `up` and `down` treat the two as one model, and `status` says if the LMCache server is down; the
model then goes on with vLLM's own cache, and `down` followed by `up` brings the server back.
`LMCACHE_MAX_LOCAL_CPU_SIZE` sets its size in GiB (40 by default). vLLM's share is set low (25 GiB), so the
LMCache server holds about twice what vLLM's own cache does and prompts do come back from it. With more for vLLM
(`--memory`), raise the LMCache size too.

```bash
uv run python -m app.aux_models fetch qwen3.5-9b   # about 19 GB, once
bash docker/vllm/run.sh
docker ps --format '{{.Names}} {{.Ports}}'   # no port for this one, and nothing on 0.0.0.0 anywhere
curl --unix-socket ~/.cache/aie-local-llm-sockets/qwen3.5-9b/server.sock http://localhost/v1/models
bash docker/stop.sh
```

`qwen3.5-9b` has its reasoning parser on and thinking off, so it answers directly ([Tutorial 1](docs/tutorial-1-run-a-local-llm.md) shows how to turn it on).

Each script accepts the launcher's options and environment variables for its model: for vLLM, `VLLM_MODEL`,
`VLLM_PORT`, `VLLM_MAX_MODEL_LEN`, `VLLM_GPU_MEMORY_UTILIZATION`, `VLLM_IMAGE` and `VLLM_EXTRA_ARGS`; the
others are listed at the top of their scripts.

llama.cpp serves a GGUF file instead of a Hugging Face model id. A small one that is not in the catalogue
needs its memory stated to start:

```bash
uv run python -m app.aux_models fetch qwen3.8-27b-gguf \
  --model Qwen/Qwen2.5-3B-Instruct-GGUF --gguf qwen2.5-3b-instruct-q4_k_m.gguf

LLAMACPP_HF_REPO=Qwen/Qwen2.5-3B-Instruct-GGUF LLAMACPP_HF_FILE=qwen2.5-3b-instruct-q4_k_m.gguf \
  bash docker/llamacpp/run.sh --memory 6
```

Larger chat models (`gpt-oss-120b`, `gemma-4-26b`, `qwen3.8-27b`, `qwen3.8-27b-long`) are started by name; see [Larger chat models](docs/large-chat-model.md).

Every image is pinned to an exact tag and digest in `config/models.yaml`, so measurements are
reproducible; override the `*_IMAGE` variable to try another build.

### Servers without a network

Every model (`unix_socket: true`, set by the templates in `config/models.yaml`) starts
with no network and is reached on a Unix socket, `~/.cache/aie-local-llm-sockets/<name>/server.sock`
(`socket_dir`), in a directory only your user can enter. Nothing of the server is reachable over TCP, not
even the ports the engine opens for itself.

vLLM and llama.cpp listen on the socket themselves. SGLang cannot, so it gets a second container,
`aie-local-llm-<name>-bridge`: [`socat`](https://hub.docker.com/r/alpine/socat), sharing the server's
network namespace, passing the socket's connections to the server's loopback port. It runs as your user,
with a read-only file system and no capabilities, GPU or model cache. The two are one model to `status`,
`check` and the gateway, and `down` stops both. They have to start together: if you restart the server by
hand, restart the sidecar too, or it stays in the old namespace. `status` and `down` remove a sidecar whose
server is no longer running.

In return:

- **The gateway is the way to it**, and has to run as the same user. For a client that needs a port (the
  benchmarks), `up NAME --tcp` or `bash docker/vllm/run.sh --tcp` publishes the entry's `port` on
  `127.0.0.1`, and the server then has a network. `--port` and the `*_PORT` variables do the same.
- **The server fetches nothing**, so a request that names an image by web address fails. Send the image in
  the request, as a `data:` URL.
- A checkpoint that is not in the catalogue (`--model`) gets a socket too, in a directory named after the
  model, and the gateway serves it under that name.

### Using Docker directly

What runs for a model is a Compose file, rendered from its engine's template in
[`app/aux_models/templates/`](app/aux_models/templates/) with the settings of `config/models.yaml`. `up`
writes it to `~/.cache/aie-local-llm-compose/<name>.yaml` (`compose_dir`). `--dry-run` prints it without
starting or writing anything (the memory check goes to standard error, so the output can be piped):

```bash
uv run python -m app.aux_models up qwen3.5-9b --dry-run > qwen3.5-9b.yaml
```

`docker compose -f qwen3.5-9b.yaml up -d` does only the start: it skips the memory check, the queue and the
check that everything the model needs is here, so `fetch` it first. For a model on a Unix socket it also
does not make the socket's directory, or remove the socket a stopped server left:
`install -d -m 700 DIR && rm -f DIR/server.sock`, with `DIR` as in the file's `volumes`. Before running it:

```bash
mkdir -p ~/.cache/huggingface ~/.cache/aie-local-llm   # or Docker creates them as root
```

The file labels the container, so `status`, `check` and `down` see it like any other. A server that stops or
fails keeps its container, so `docker logs aie-local-llm-<name>` still shows why; `status` lists it as
`exited`. The next `up` replaces it, and `down` removes it.

### Memory settings

DGX Spark's CPU and GPU share one memory pool. `config/models.yaml` states each model's need in GiB
(`gpu_gib`, `host_gib`), and the launcher turns `gpu_gib` into the server's memory fraction. vLLM's
`--gpu-memory-utilization` is a fraction of the **whole machine's** memory; SGLang's `--mem-fraction-static`
is a fraction of what is **free when it starts**, so a printed SGLang file is right only while the free
memory stays as it was. It measures after loading its own libraries, which the launcher allows for (`startup_gib`). Change the memory for one start with `--memory GIB` or the
`*_GPU_MEMORY_UTILIZATION` variable (`SGLANG_MEM_FRACTION_STATIC` for `docker/sglang/run.sh`). llama.cpp
allocates its KV cache up front, from its context length.

The fraction sizes the KV cache; it is not a cap on everything a server takes. The embedders and rerankers
have no KV cache, and their memory grows with the requests they get (see
[Tutorial 5](docs/tutorial-5-run-everything-together.md#2-check-the-real-memory-budget)).

Note that `docker stats` does not show memory a container allocates on the GPU, and counts the page cache of
the weight files the container has read, which is still available to others. Also,
`nvidia-smi --query-gpu=memory.total` reports `N/A` on this unified-memory hardware. For how much a
specific running container is using,
`nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` attributes usage per
process (`status` does this per model). For the box's real total/used at a glance (including non-GPU
usage), read `/proc/meminfo` directly:

```bash
watch -n1 "awk '/MemTotal/{t=\$2}/MemAvailable/{a=\$2}END{printf \"Used: %.1f GB / %.1f GB\n\",(t-a)/1048576,t/1048576}' /proc/meminfo"
```

### Hosting other models

Embedders, rerankers, a document parser and a decision model (`kev-4b`) each run in their own container.
Call them through the gateway. To call a server itself, use its [socket](#servers-without-a-network).

```bash
uv run python -m app.aux_models up embed-8b rerank-8b parse
uv run python -m app.aux_models up embed-8b-nvfp4             # another checkpoint
uv run python -m app.aux_models down all
```

`docker/nemotron-{embed,rerank,parse}/run.sh` start `embed-8b`, `rerank-8b` and `parse`, and accept the
`NEMOTRON_*` variables. See [Auxiliary services](docs/aux-services.md) for what a client must send. Each
has its own tutorial with a worked request/response:
[embedder](docs/tutorial-2-embedding-model.md), [reranker](docs/tutorial-3-reranking-model.md),
[parser](docs/tutorial-4-document-parsing-model.md). The embedder and reranker also come as smaller and
4-bit checkpoints, compared in [Benchmarking](docs/benchmarking.md#smaller-and-quantized-checkpoints).

### Running engines safely

- A container either publishes its port on `127.0.0.1` only or has no network at all, and `up` stops one
  that is otherwise.
  After starting anything by hand, check `docker ps --format '{{.Names}} {{.Ports}}'` for `0.0.0.0` or
  `[::]`.
- No model server is given `HF_TOKEN`; only `fetch`, which runs on the host, uses it.
- Engines run as your user (`--user $(id -u):$(id -g)`), not root, so files they write to the shared
  Hugging Face cache stay owned by you. The cache is mounted at `/hf-cache` (`HF_HOME`), and `HOME=/tmp`
  gives compile and JIT caches a writable place.
- If earlier root-run containers left root-owned files in the cache, engines log harmless "Permission
  denied ... tree cache" warnings; fix ownership once with
  `sudo chown -R "$(id -u):$(id -g)" ~/.cache/huggingface`.

## Running the gateway

```bash
uv sync
uv run python -m app        # http://127.0.0.1:9100, from config/models.yaml
```

```bash
curl http://127.0.0.1:9100/health         # every running model, by role
curl http://127.0.0.1:9100/v1/models      # every name a request can use, with its status
curl -X POST http://127.0.0.1:9100/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "chat-main", "messages": [{"role": "user", "content": "hi"}]}'
```

A model that is in the catalogue but not running gets a 503 that names the command to start it, or is
[started on request](docs/gateway.md#starting-on-request) if its entry allows that.
[The gateway](docs/gateway.md) lists every endpoint, the aliases and errors. To route to a server run elsewhere,
add an entry with `base_url` and no runtime.

Set an API key if anything else runs on the machine; without one the gateway is open to every local program:

```bash
uv run python -m app.keys new NAME     # written to .env, not printed; --scope admin may also stop models
```

See [Access](docs/gateway.md#access) for scopes and the checks on browser requests. A key can also be held to
a number of [requests and tokens per minute](docs/gateway.md#rate-limits).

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
bash docker/vllm/run.sh --tcp   # the benchmark needs a port
uv run python bench/serve_bench.py wait --base-url http://127.0.0.1:8000/v1

uv run python bench/serve_bench.py run --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3.5-9B --label vllm-9b --tests decode,concurrency,json
```

- Stop the system:
```bash
bash docker/stop.sh
```

This restricts `--tests` to the three that pass against the quickstart's default launch settings.
`prefill`'s longest default `--prefill-lengths` (32768) does not fit the default context of 32,768 tokens
together with a reply, and `tools` needs the engine started with `--enable-auto-tool-choice` and a
`--tool-call-parser` for the model (via `VLLM_EXTRA_ARGS`); see
[docs/benchmarking.md](docs/benchmarking.md)'s workflow for a real run with all five tests.

`bench/aux_bench.py` benchmarks the embedder, reranker, and parser the same way — see
[docs/benchmarking.md](docs/benchmarking.md#benchmarking-the-embedder-reranker-and-parser).

## Running the tests

```bash
uv run pytest
```

No GPU, Docker, or network access required — the model servers are replaced with fakes through FastAPI's
`dependency_overrides` in `tests/conftest.py`.
