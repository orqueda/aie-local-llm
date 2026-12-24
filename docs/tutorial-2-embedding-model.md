# Tutorial 2: Serve an embedding model (Nemotron-3.5-Embed-8B)

This walks through serving [`nvidia/Nemotron-3.5-Embed-8B-BF16`](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16)
through vLLM as a standalone embedding service, and requesting a vector from it directly.

Unlike Tutorial 1's chat model, this one isn't called by this repo's gateway at all — `docker/nemotron-embed/run.sh`
just hosts the model on its own port (`127.0.0.1:8010`) with the standard OpenAI-compatible `/v1/embeddings`
endpoint. Any application that needs embeddings calls that endpoint directly; this repo only runs the container.

## 0. Prerequisites

```bash
nvidia-smi          # confirm the GPU is visible
docker --version    # confirm Docker + the NVIDIA Container Toolkit are set up
```

Set an HF token so the download is authenticated. Copy `.env.example` to `.env` and fill in `HF_TOKEN`
there (never export a token directly on the command line, where it would land in shell history):

```bash
cp .env.example .env
# edit .env and set HF_TOKEN=hf_xxx  # https://huggingface.co/docs/hub/en/security-tokens
```

`docker/nemotron-embed/run.sh` loads the repo-root `.env` itself and passes `HF_TOKEN` through to the
container automatically — no need to export it in your shell.

## 1. Launch vLLM with this model

```bash
cd aie-local-llm
bash docker/nemotron-embed/run.sh
```

The first run downloads the model to `~/.cache/huggingface` (BF16 weights are ~16.75 GB) — expect this
step to take a while depending on your network. Wait for it to come up:

```bash
until curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8010/health | grep -q 200; do
  sleep 3
done
echo "Embedding server is ready"
docker ps --filter name=aie-local-llm-nemotron-embed --format '{{.Names}} {{.Ports}}'   # confirm 127.0.0.1, not 0.0.0.0
```

If it doesn't come up, check the logs: `docker logs aie-local-llm-nemotron-embed`.

## 2. Request an embedding

```bash
curl -X POST http://127.0.0.1:8010/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nvidia/Nemotron-3.5-Embed-8B-BF16",
    "input": ["The DGX Spark uses unified CPU/GPU memory."]
  }'
```

This returns a single 4096-dimensional vector:

```json
{
  "object": "list",
  "data": [{"object": "embedding", "index": 0, "embedding": [0.0123, -0.0456, ...]}],
  "model": "nvidia/Nemotron-3.5-Embed-8B-BF16",
  "usage": {"prompt_tokens": 8, "total_tokens": 8}
}
```

`input` also accepts a list of multiple strings — one embedding comes back per input, in the same order.
This model supports Matryoshka dimension slicing and native image/PDF-page input too; see the model card
for those request shapes.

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
| `/health` never returns 200 | Model still downloading/loading | `docker logs -f aie-local-llm-nemotron-embed` and wait |
| `/v1/embeddings` returns 404 or a model-not-found error | `model` in the request body doesn't match `NEMOTRON_EMBED_MODEL` the container was launched with | `curl http://127.0.0.1:8010/v1/models` to see the served name |
| `docker logs` shows "sending unauthenticated requests to the HF Hub" | `HF_TOKEN` isn't set in `.env` | Set it in `.env` (see step 0), then `bash docker/stop.sh` and relaunch |
| `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` shows much more than ~17-20 GB | Unlikely for a pooling model — it doesn't grow a KV cache the way a chat model does | Confirm no other container is also loaded on the GPU |

## Next step

See [Tutorial 3](tutorial-3-reranking-model.md) for serving a reranker the same way, or
[Tutorial 5](tutorial-5-run-everything-together.md) for running the LLM, embedder, reranker, and
parser all at once.
