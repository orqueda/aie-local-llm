# Tutorial 1: Run a local LLM (Qwen3.5-9B)

This walks through serving a single local model — [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B)
— through vLLM, and talking to it via this project's OpenAI-compatible gateway. Just the shortest path
from zero to a working local LLM endpoint.

Qwen3.5-9B is a good first model for this box: 9B parameters, comfortably inside this DGX Spark's 128GB
of unified memory, and small enough to load in a few minutes.

## 0. Prerequisites

```bash
nvidia-smi          # confirm the GPU is visible
docker --version    # confirm Docker + the NVIDIA Container Toolkit are set up
```

Set an HF token so the download is authenticated — without one you'll see
`Warning: You are sending unauthenticated requests to the HF Hub` in the container logs, and get lower
rate limits and slower downloads (a token is also required if `Qwen/Qwen3.5-9B` is ever gated).
Copy `.env.example` to `.env` and fill in `HF_TOKEN` there (never export a token directly on the
command line, where it would land in shell history):

```bash
[ -f .env ] || cp .env.example .env   # keeps an existing .env
# edit .env and set HF_TOKEN=hf_xxx  # https://huggingface.co/docs/hub/en/security-tokens
```

`docker/vllm/run.sh` loads the repo-root `.env` itself and passes `HF_TOKEN` through to the
container automatically — no need to export it in your shell.

## 1. Launch vLLM with this model

`Qwen/Qwen3.5-9B` is the script's default model, `qwen3.5-9b` in `config/models.yaml`. It is a *reasoning*
model: left to itself it writes a chain-of-thought before every answer, even for something like "12\*17".
Its entry therefore sets `--reasoning-parser qwen3`, which keeps the thinking apart from the answer, and
`--default-chat-template-kwargs '{"enable_thinking":false}'`, which skips the chain-of-thought for quick,
direct answers (the model's own documented switch, see
[Qwen's vLLM deployment guide](https://qwen.readthedocs.io/en/latest/deployment/vllm.html)).

The server runs without a network ([why](../README.md#servers-without-a-network)), so download the model
first, once:

```bash
cd aie-local-llm
uvx --from 'huggingface_hub[cli]' hf download Qwen/Qwen3.5-9B \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a
bash docker/vllm/run.sh
```

For harder questions where you want the model to reason, turn thinking on:

```bash
VLLM_EXTRA_ARGS='--default-chat-template-kwargs {"enable_thinking":true}' bash docker/vllm/run.sh
```

Each request then takes longer and needs a larger `max_tokens`. vLLM logs a "duplicate keys" note and uses
your value. The reasoning comes back in the response's `reasoning` field, so `content` holds only the final
answer. The gateway returns both as the server sends them.

Before starting, the script checks that the model fits in free memory and is downloaded, and refuses if not.
The download goes to `~/.cache/huggingface` (about 19 GB). The script returns when the server answers. If
that takes longer than 10 minutes, the server keeps starting; this waits for it:

```bash
uv run python -m app.aux_models wait qwen3.5-9b
```

If it doesn't come up, check the logs:

```bash
docker logs aie-local-llm-qwen3.5-9b
```

## 2. Start the gateway

The gateway reads the same `config/models.yaml` and finds which of its models are running, so there is
nothing to configure. [The gateway](gateway.md) describes everything it serves.

```bash
uv sync
uv run python -m app        # http://127.0.0.1:9100
```

```bash
curl http://127.0.0.1:9100/health
# {"status":"ok","chat":[{"name":"qwen3.5-9b","model":"Qwen/Qwen3.5-9B","url":"http://qwen3.5-9b.socket/v1"}],
#  "decision":[],"embed":[],"rerank":[],"parse":[]}

curl http://127.0.0.1:9100/v1/models
# every alias and entry, e.g. {"id":"chat-main","role":"chat","status":"running", ...}
```

## 3. Ask it something

With thinking disabled (step 1), this should answer directly and quickly:

```bash
curl -X POST http://127.0.0.1:9100/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3.5-9B",
    "messages": [{"role": "user", "content": "What is 12*17? Answer with just the number, no explanation."}],
    "max_tokens": 50,
    "temperature": 0
  }'
```

This should return `"204"` in well under a second, with `"finish_reason": "stop"`.

> **Note:** `enable_thinking: false` only suppresses the `<think>...</think>` chain-of-thought block — it
> doesn't stop the model from being conversationally verbose. Drop the "answer with just the number"
> instruction and ask plainly `"What is 12*17?"`, and Qwen3.5-9B will still walk through the arithmetic
> step by step in its final answer (that's normal model behavior, not a thinking leak — there's still no
> `<think>` tag in it). With only `max_tokens: 50` that walkthrough gets cut off mid-explanation
> (`"finish_reason": "length"`); either raise `max_tokens` to ~200 to let it finish, or do what we did
> above and ask for a direct answer in the prompt.

Or point any OpenAI-client-compatible application at `http://<this-host>:9100/v1` — this is the whole
point of the gateway being OpenAI-compatible.

## 4. (Optional) try the UI

```bash
uv sync --extra ui
uv run streamlit run ui/app.py --server.port 8502
```

Open `http://localhost:8502`, pick the model, and chat.

## 5. Clean up

```bash
bash docker/stop.sh
```

This model's weights stay in the shared Hugging Face cache (`~/.cache/huggingface`) for next time. If
this box is short on disk space and `Qwen/Qwen3.5-9B` won't be needed again soon, remove it with the
`hf` CLI (`huggingface_hub`'s own cache tool — it also cleans up the deduplicated blob storage
underneath, unlike a plain `rm -rf` on the model's folder):

```bash
uvx --from 'huggingface_hub[cli]' hf cache ls                              # see what's cached and how much space it uses
uvx --from 'huggingface_hub[cli]' hf cache rm model/Qwen/Qwen3.5-9B --yes   # remove it; re-downloading later is slow but always works
```

If you also ran this project's own tests, lint, or type checks while following along, clear their local
caches too — safe to delete, since they're already gitignored and regenerate automatically on the next
run:

```bash
find . -path ./.venv -prune -o \
  \( -name "__pycache__" -o -name ".ruff_cache" -o -name ".pytest_cache" -o -name ".mypy_cache" \) \
  -exec rm -rf {} +
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| The script says `not started` ... `does not fit` | Other models or programs hold the memory | `uv run python -m app.aux_models check qwen3.5-9b` shows the figures; stop something, or pass `--memory GIB` |
| `docker logs` shows a CUDA OOM during model load | Something else took memory after the check, or `--force` was used | `uv run python -m app.aux_models status` / `bash docker/stop.sh`, then retry |
| vLLM fails to recognize the model's architecture | Pinned vLLM image predates this model | Pull a newer `vllm/vllm-openai` tag and update the image in `config/models.yaml` |
| `/health` of the server never returns 200 | Model still downloading/loading | `docker logs -f aie-local-llm-qwen3.5-9b` and wait; this model takes about 3 to 4 minutes to load once downloaded |
| Gateway returns 503, `The model is not running...` | The container is not up, or still loading | Start it with the command in the message; `uv run python -m app.aux_models status` shows its state |
| Gateway returns 502 | The model server failed the request | `docker logs aie-local-llm-qwen3.5-9b` |
| Gateway returns 404, `There is no model '...'` | The request's `"model"` is not an alias, a name or a model id in `config/models.yaml` | Send `chat-main`, `qwen3.5-9b` or `Qwen/Qwen3.5-9B`; `curl http://127.0.0.1:9100/v1/models` lists the names |
| `docker logs` shows "sending unauthenticated requests to the HF Hub" | `HF_TOKEN` isn't set in `.env` | Set it in `.env` (see step 0), then `bash docker/stop.sh` and relaunch |
| Answer is slow or cut off before it starts | Thinking is on (`VLLM_EXTRA_ARGS`, or another reasoning model) | Relaunch without the override (step 1), or raise `max_tokens` |
| Answer is truncated or ends with garbled text (e.g. a stray `cw` near `</think>`) | A Qwen3 model that is not in `config/models.yaml` was launched without `--reasoning-parser qwen3`, so vLLM can't split thinking from the answer | Relaunch with `VLLM_EXTRA_ARGS` including `--reasoning-parser qwen3` |
| `"finish_reason": "length"` and the answer stops mid-sentence, but there's no `<think>` tag anywhere | Thinking is correctly disabled, but Qwen3.5-9B still explains its reasoning in the final answer and ran out of `max_tokens` | Not a thinking leak — either raise `max_tokens` (~200 for simple arithmetic) or ask for a direct answer in the prompt, as in step 3 |
| `docker logs` shows repeated warnings like `Attempted to load weight layers.N.linear_attn.norm.weight with dtype torch.float32 into parameter with dtype torch.bfloat16` | Harmless: this checkpoint stores a handful of normalization weights (in its linear-attention blocks) in fp32 for numerical stability, same as several other hybrid-attention models; vLLM downcasts them to match `--dtype bfloat16` | Nothing to fix — it's not a quantization fallback and doesn't affect the rest of the model, which loads as bf16 throughout |

## Next step

See [Tutorial 2](tutorial-2-embedding-model.md), [Tutorial 3](tutorial-3-reranking-model.md), and
[Tutorial 4](tutorial-4-document-parsing-model.md) for serving an embedder, a reranker, or a
document-parsing model the same way, each in its own container on its own port. See
[Tutorial 5](tutorial-5-run-everything-together.md) for running all four at once.
