# Tutorial 3: Serve a reranking model (Nemotron-3.5-Rerank-8B)

This walks through serving [`nvidia/Nemotron-3.5-Rerank-8B-BF16`](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16)
through vLLM as a standalone reranking service, and scoring a query/document pair directly.

`docker/nemotron-rerank/run.sh` hosts the model on its own port (`127.0.0.1:8011`), and this tutorial calls it
directly; [the gateway](gateway.md#reranking) ranks a list of documents in one request. This is a cross-encoder: given a query and a candidate
document together, it returns a single relevance score, meant for reordering a shortlist a retrieval step
already produced — not for generating text.

## 0. Prerequisites

```bash
nvidia-smi          # confirm the GPU is visible
docker --version    # confirm Docker + the NVIDIA Container Toolkit are set up
uv sync             # the launch script runs through uv
```

Set an HF token so the download is authenticated. Copy `.env.example` to `.env` and fill in `HF_TOKEN`
there (never export a token directly on the command line, where it would land in shell history):

```bash
[ -f .env ] || cp .env.example .env   # keeps an existing .env
# edit .env and set HF_TOKEN=hf_xxx  # https://huggingface.co/docs/hub/en/security-tokens
```

The launch script loads the repo-root `.env` itself and passes `HF_TOKEN` through to the container by
name — no need to export it in your shell.

## 1. Launch vLLM with this model

```bash
cd aie-local-llm
bash docker/nemotron-rerank/run.sh
```

Before pulling the image, the script generates a chat-template file from the model's own tokenizer and
caches it under `docker/nemotron-rerank/.generated/`, one file per model and revision (gitignored — this is
derived from the model, not source-controlled; delete the directory to force it to regenerate).
The first full run also downloads the model's BF16 weights (~16.75 GB). Wait for it to come up:

```bash
until curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8011/health | grep -q 200; do
  sleep 3
done
echo "Reranker is ready"
docker ps --filter name=aie-local-llm-rerank-8b --format '{{.Names}} {{.Ports}}'   # confirm 127.0.0.1, not 0.0.0.0
```

If it doesn't come up, check the logs: `docker logs aie-local-llm-rerank-8b`.

## 2. Score a query/document pair

This checkpoint is served with `/classify` rather than the generic `/score` or `/rerank` endpoints —
NVIDIA's own model card warns those can mishandle this model's image-placeholder tokens. Send the query
and the candidate document as separate messages with `role: "query"` / `role: "document"`:

```bash
curl -X POST http://127.0.0.1:8011/classify \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nvidia/Nemotron-3.5-Rerank-8B-BF16",
    "messages": [
      {"role": "query", "content": [{"type": "text", "text": "What chip does the DGX Spark use?"}]},
      {"role": "document", "content": [{"type": "text", "text": "The DGX Spark is built around the NVIDIA GB10 Grace Blackwell Superchip."}]}
    ],
    "add_special_tokens": false,
    "use_activation": false
  }'
```

With `use_activation: false`, `data[0].probs[0]` is a raw relevance logit, not a 0-1 probability — compare
scores for the same query across candidates, higher (less negative) means more relevant. A relevant
document for that query scores around `-1.15`; swapping in an unrelated document (e.g. "Bananas are a
good source of potassium.") for the same query scores around `-3.83` — clearly lower.

### Other checkpoints

`config/models.yaml` lists other checkpoints, each with its own name and port: `rerank-8b-nvfp4` (8B NVFP4,
port 8016), `rerank-1b` (1B BF16, 8017) and `rerank-1b-nvfp4` (1B NVFP4, 8018). Start one by name:

```bash
uv run python -m app.aux_models down rerank-8b        # optional: they also run side by side if they fit
uv run python -m app.aux_models up rerank-8b-nvfp4    # 127.0.0.1:8016
```

Send the checkpoint's own name as `model`, to its own port. Its container is named after it
(`aie-local-llm-rerank-8b-nvfp4`). Scores from different checkpoints are not on a common scale.
Speed, memory and quality are compared in
[Benchmarking](benchmarking.md#smaller-and-quantized-checkpoints).

## 3. Clean up

```bash
bash docker/stop.sh
```

```bash
uvx --from 'huggingface_hub[cli]' hf cache ls
uvx --from 'huggingface_hub[cli]' hf cache rm model/nvidia/Nemotron-3.5-Rerank-8B-BF16 --yes
```

The generated chat-template file is small and harmless to leave in place; remove it with
`rm -rf docker/nemotron-rerank/.generated/` if you want a clean slate.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `docker logs` shows a CUDA OOM during model load | Another engine/model container is still running and holding memory | `docker ps` / `bash docker/stop.sh`, then retry |
| `/health` never returns 200 | Model still downloading/loading, or the chat-template generation step is still running | `docker logs -f aie-local-llm-rerank-8b` and wait |
| `/classify` returns 400 about an unexpected role | `messages` isn't using `role: "query"` / `role: "document"` | Match the request shape in step 2 exactly |
| Scores look reversed or unhelpful | Forgot `add_special_tokens: false` or `use_activation: false`, or used `/score`/`/rerank` instead of `/classify` | Use the exact request in step 2 |
| Chat-template generation step fails with a tokenizer error | `HF_TOKEN` missing/invalid, or the model repo changed | Check `.env`, then delete `docker/nemotron-rerank/.generated/` and retry |
| `docker logs` shows "sending unauthenticated requests to the HF Hub" | `HF_TOKEN` isn't set in `.env` | Set it in `.env` (see step 0), then `bash docker/stop.sh` and relaunch |

## Next step

See [Tutorial 4](tutorial-4-document-parsing-model.md) for serving the document-parsing model the same
way, or [Tutorial 5](tutorial-5-run-everything-together.md) for running the LLM, embedder, reranker,
and parser all at once.
