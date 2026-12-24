# Tutorial 5: Run the LLM, embedder, reranker, and parser together

This walks through launching all four hosted models at once — the chat LLM (Tutorial 1) plus the
embedder, reranker, and parser (Tutorials 2-4) — on one DGX Spark, and budgeting the shared unified
memory pool across them so none of the four fails to start.

Each one is still its own independent container on its own port; nothing here changes that. The only
new thing this tutorial covers is *order* and *memory headroom* when running several at once, since
`--gpu-memory-utilization` (every script's own knob) is a fraction of this box's **entire** memory pool,
not of any one model's size — so launching several engines together means each one's fraction has to
account for what's already running, not just its own needs.

## 0. Prerequisites

Complete Tutorials 1-4 first (or at least skim them) — this tutorial assumes the four model repos are
already cached and doesn't re-explain each service's request shape.

```bash
nvidia-smi          # confirm the GPU is visible
docker --version    # confirm Docker + the NVIDIA Container Toolkit are set up
free -g              # see total/available memory before starting anything
```

## 1. Launch in order: smallest and most predictable first

Launch the three auxiliary models before the chat LLM, and wait for each one to report healthy before
starting the next. This isn't just tidiness — each engine measures how much memory is *actually* free
on the device at the moment it starts (not just its own fraction in isolation), so a clean, sequential
launch gives each one an accurate picture of what's already spoken for:

```bash
cd aie-local-llm

bash docker/nemotron-parse/run.sh
until curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8012/health | grep -q 200; do sleep 5; done
echo "parse ready"

bash docker/nemotron-embed/run.sh
until curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8010/health | grep -q 200; do sleep 5; done
echo "embed ready"

bash docker/nemotron-rerank/run.sh
until curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8011/health | grep -q 200; do sleep 5; done
echo "rerank ready"

VLLM_MODEL=Qwen/Qwen3.5-9B bash docker/vllm/run.sh
until curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health | grep -q 200; do sleep 5; done
echo "LLM ready"
```

Confirm all four are up and still loopback-only:

```bash
docker ps --format '{{.Names}} {{.Ports}}'
```

## 2. Check the real memory budget

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

Measured on this box, with every script's own *default* `--gpu-memory-utilization` left untouched
(parse `0.03`, embed `0.3`, rerank `0.3`, vLLM chat `0.4`) and `Qwen/Qwen3.5-9B` as the chat model:

| Service | Measured usage |
|---|---|
| Parser | ~2.9 GB |
| Embedder | ~17.1 GB |
| Reranker | ~17.1 GB |
| Chat LLM | ~47.4 GB |
| **Total** | **~84.5 GB of ~121.69 GB** |

That leaves roughly **37 GB** of headroom for the host OS, other local services on this box, and some
margin — no script's default needed raising to make all four fit together, as long as they're launched
in this order. If you swap in a bigger chat model (e.g. this project's NVFP4-quantized 27B default),
redo this measurement — its footprint is a different shape (less raw weight, more room used by KV
cache at a given `--max-model-len`) and may leave much less headroom; lower
`VLLM_GPU_MEMORY_UTILIZATION` if the chat engine fails to start or `nvidia-smi` shows the total
creeping close to the box's full pool.

## 3. Confirm each one still works, concurrently

```bash
# Gateway -> chat LLM
uv run uvicorn app.main:app --port 9100 &
curl http://127.0.0.1:9100/v1/chat/completions -X POST -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.5-9B","messages":[{"role":"user","content":"Say OK."}],"max_tokens":10,"temperature":0}'

# Embedder
curl -X POST http://127.0.0.1:8010/v1/embeddings -H "Content-Type: application/json" \
  -d '{"model":"nvidia/Nemotron-3.5-Embed-8B-BF16","input":["test"]}'

# Reranker
curl -X POST http://127.0.0.1:8011/classify -H "Content-Type: application/json" \
  -d '{"model":"nvidia/Nemotron-3.5-Rerank-8B-BF16","messages":[{"role":"query","content":[{"type":"text","text":"q"}]},{"role":"document","content":[{"type":"text","text":"d"}]}],"add_special_tokens":false,"use_activation":false}'

# Parser
curl -X POST http://127.0.0.1:8012/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"nvidia/Nemotron-3.5-Parse","messages":[{"role":"user","content":[{"type":"text","text":"Say OK."}]}],"max_tokens":10,"temperature":0}'
```

Each should return a normal response — the point of this step is confirming none of the four degraded
or crashed once all four were sharing the memory pool, not just that each one came up individually.

## 4. Clean up

```bash
kill %1   # stop the gateway started with `&` in step 3, if still running
bash docker/stop.sh
```

See each tutorial's own "Clean up" step (1-4) for removing cached weights with `hf cache rm` if you
don't need them again soon.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| A later container exits right after starting, logs mention KV cache / available memory | Launched out of order, or a model bigger than this tutorial's example pushed the cumulative total over the pool | Launch smallest/most memory-predictable first (step 1); lower that container's own `--gpu-memory-utilization` env var and retry |
| `nvidia-smi --query-compute-apps` total is close to the full pool with nothing obviously wrong yet | Little headroom left for host OS / other local services on this box | Stop a service you're not actively using, or lower one or more `--gpu-memory-utilization` values |
| Everything starts, but the chat LLM is slower or drops `max_model_len` | Less KV-cache budget than when it runs alone, since the other three models already claimed part of the pool | Expected trade-off of running concurrently; raise `VLLM_GPU_MEMORY_UTILIZATION` if there's still headroom per step 2, or lower `VLLM_MAX_MODEL_LEN` |
| One container fails to start with the others already running, but starts fine alone | Confirms a genuine budget conflict, not a config error | Stop everything (`bash docker/stop.sh`), relaunch in the order from step 1, re-measure after each one |

## Next step

Revisit [Tutorial 1](tutorial-1-run-a-local-llm.md), [Tutorial 2](tutorial-2-embedding-model.md),
[Tutorial 3](tutorial-3-reranking-model.md), or [Tutorial 4](tutorial-4-document-parsing-model.md) for
each service's own request/response details.
