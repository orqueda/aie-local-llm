# Tutorial 2: Serve an embedding model (Nemotron-3.5-Embed-8B)

This walks through serving [`nvidia/Nemotron-3.5-Embed-8B-BF16`](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16)
through vLLM as a standalone embedding service, and requesting a vector from it directly.

`docker/nemotron-embed/run.sh` hosts the model in its own container with the standard
OpenAI-compatible `/v1/embeddings` endpoint. This tutorial calls that endpoint directly, to show what the model
expects. The server has no network port: it listens on a
[Unix socket](../README.md#servers-without-a-network) that only your user can open. Through [the gateway](gateway.md#embeddings), `input_type` adds that format for you.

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

The download step below loads the repo-root `.env` itself — no need to export the token in your shell.
The model server is not given it.

## 1. Launch vLLM with this model

```bash
cd aie-local-llm
uv run python -m app.aux_models fetch embed-8b   # once: the image and the weights
bash docker/nemotron-embed/run.sh
```

`fetch` downloads the model to `~/.cache/huggingface` (BF16 weights are ~16.75 GB) — expect this step to
take a while depending on your network. The script returns when the server answers, or after 10 minutes
while it is still loading. This loop waits in either case:

```bash
SOCK=~/.cache/aie-local-llm-sockets/embed-8b/server.sock   # the server's socket; it has no port
until curl -s -o /dev/null -w '%{http_code}' --unix-socket "$SOCK" http://localhost/health | grep -q 200; do
  sleep 3
done
echo "Embedding server is ready"
docker ps --filter name=aie-local-llm-embed-8b --format '{{.Names}} {{.Ports}}'   # no port listed
```

If it doesn't come up, check the logs: `docker logs aie-local-llm-embed-8b`.

## 2. Request an embedding

This model expects a prefix on every input: `query: ` for a search query, `passage: ` for a document.
Without it the request still succeeds, but the vectors are not the ones the model was trained to produce.

```bash
curl --unix-socket "$SOCK" -X POST http://localhost/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nvidia/Nemotron-3.5-Embed-8B-BF16",
    "input": [
      "query: Which chip is in the DGX Spark?",
      "passage: The DGX Spark is built around the GB10 chip."
    ],
    "add_special_tokens": false
  }'
```

The response holds one 4096-dimensional, L2-normalized vector per input, in `data[].embedding`, so a dot
product between two of them is their cosine similarity.

If your own text can contain control strings such as `[INST]` or `</s>`, insert a zero-width non-joiner
(U+200C) after each `[` and `<` (not in the prefix), as the model's chat template does. Without it they
are read as control tokens and the vector changes a great deal. Or let the server add the prefix and do
the escaping: `/v2/embed` takes an `input_type` of `query` or `document` instead:

```bash
curl --unix-socket "$SOCK" -X POST http://localhost/v2/embed \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nvidia/Nemotron-3.5-Embed-8B-BF16",
    "input_type": "query",
    "inputs": [{"content": [{"type": "text", "text": "Which chip is in the DGX Spark?"}]}],
    "embedding_types": ["float"]
  }'
```

Vectors from different checkpoints or dimensions must not be mixed: re-embed your documents when you
change the model. This model also supports Matryoshka dimension slicing and image input; see the model
card for those request shapes.

### Other checkpoints

`config/models.yaml` lists other checkpoints, each with its own name: `embed-8b-nvfp4` (8B NVFP4),
`embed-1b` (1B BF16) and `embed-1b-nvfp4` (1B NVFP4). Start one by name:

```bash
uv run python -m app.aux_models down embed-8b        # optional: they also run side by side if they fit
uv run python -m app.aux_models up embed-8b-nvfp4
```

Send the checkpoint's own name as `model`, to its own socket. The socket's directory and the container are
named after it (`aie-local-llm-embed-8b-nvfp4`). 1B vectors have 2048 dimensions. Keep a separate index for each
checkpoint.
Speed, memory and quality are compared in
[Benchmarking](benchmarking.md#smaller-and-quantized-checkpoints).

## 3. Clean up

```bash
bash docker/stop.sh
```

This model's weights stay in the shared Hugging Face cache (`~/.cache/huggingface`) for next time. To
remove them:

```bash
uvx --from 'huggingface_hub[cli]' hf cache ls
uvx --from 'huggingface_hub[cli]' hf cache rm model/nvidia/Nemotron-3.5-Embed-8B-BF16 --yes
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `docker logs` shows a CUDA OOM during model load | Another engine/model container is still running and holding memory | `docker ps` / `bash docker/stop.sh`, then retry |
| `/health` never returns 200 | Model still loading | `docker logs -f aie-local-llm-embed-8b` and wait |
| `/v1/embeddings` returns 404 or a model-not-found error | `model` in the request body doesn't match the model the container was launched with, or the request went to another checkpoint's socket | `uv run python -m app.aux_models status` shows what runs; the socket's directory is the entry's name |
| `docker logs` shows "sending unauthenticated requests to the HF Hub" | `HF_TOKEN` isn't set in `.env` | Set it in `.env` (see step 0), then `bash docker/stop.sh` and relaunch |
| `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` shows much more than ~17 GB | Normal after heavy use: memory grew to ~25 GB under large batches | Budget for the higher figure, or send smaller batches. Lowering `NEMOTRON_EMBED_GPU_MEMORY_UTILIZATION` does not help: this model has no KV cache for it to size |

## Next step

See [Tutorial 3](tutorial-3-reranking-model.md) for serving a reranker the same way, or
[Tutorial 5](tutorial-5-run-everything-together.md) for running the LLM, embedder, reranker, and
parser all at once.
