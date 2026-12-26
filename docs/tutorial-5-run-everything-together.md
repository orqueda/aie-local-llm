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
launch gives each one an accurate picture of what's already spoken for.

Optional: watch the running total in a second terminal while you launch each one, so you see the
headroom shrink in real time rather than only checking at the end.
`nvidia-smi --query-gpu=memory.total` reports `N/A` on this unified-memory hardware, so read
`/proc/meminfo` directly instead:

```bash
watch -n1 "awk '/MemTotal/{t=\$2}/MemAvailable/{a=\$2}END{printf \"Used: %.1f GB / %.1f GB\n\",(t-a)/1048576,t/1048576}' /proc/meminfo"
```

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

VLLM_MODEL=Qwen/Qwen3.5-9B \
VLLM_EXTRA_ARGS='--reasoning-parser qwen3 --default-chat-template-kwargs {"enable_thinking":false}' \
  bash docker/vllm/run.sh
until curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health | grep -q 200; do sleep 5; done
echo "LLM ready"
```

The three smaller services can also be started with one command, which waits for each in turn:
`uv run python -m app.aux_models up all` (`status` shows their memory, `down all` stops them).

Same flags as [Tutorial 1](tutorial-1-run-a-local-llm.md#1-launch-vllm-with-this-model) — without them,
`Qwen/Qwen3.5-9B` reasons by default, and every chat request in step 3 comes back with a long
`<think>...</think>` block ahead of the actual answer.

Confirm all four are up and still loopback-only:

```bash
docker ps --format '{{.Names}} {{.Ports}}'
```

## 2. Check the real memory budget

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv   # per-process breakdown
cat /proc/meminfo | awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{printf "Used: %.1f GB / %.1f GB\n",(t-a)/1048576,t/1048576}'   # box-wide total
```

Measured on a quiet DGX Spark (no desktop session, nothing else running) with every script's own
*default* `--gpu-memory-utilization` left untouched (parse `0.03`, embed `0.3`, rerank `0.3`, vLLM chat
`0.4`) and `Qwen/Qwen3.5-9B` as the chat model:

| Service | Measured usage |
|---|---|
| Parser | ~2.9 GB |
| Embedder | ~17.1 GB |
| Reranker | ~17.1 GB |
| Chat LLM | ~47-52 GB |
| **Total** | **~84-89 GB of ~121.69 GB** |

The chat LLM's own figure isn't a fixed point: `--gpu-memory-utilization` sizes the KV cache from
whatever's *actually free* the moment vLLM profiles startup, not a fixed byte target, so it varies by a
few GB run to run depending on exactly what else is resident at that instant. Treat the table as a
ballpark, not an exact budget.

The parser's defaults have changed since that measurement (memory fraction `0.04`, with its draft model
on): it now holds ~3.4 GB at rest and ~4.1 GB under load, so allow about 0.5 GB more than the table.
The embedder and reranker have moved to vLLM 0.34.0 since then and now hold ~17.3 GB each at rest.

These are at-rest figures. Under heavy load the embedder grew to ~25 GB and the reranker to ~29 GB
(each measured with large batches while the other services were idle), about 20 GB more than the table. Leave room for that if all
services will be busy.

**Two things that `nvidia-smi --query-compute-apps` alone won't show you:**

1. **Summing its rows undercounts the real total.** On a desktop box (running a GUI session, browser,
   or other host processes alongside these containers) `/proc/meminfo`'s total can run well above the
   sum of the four `nvidia-smi` rows — 10-15 GB higher isn't unusual. Trust the `/proc/meminfo` number
   from step 2 for real headroom, not the GPU-process sum.
2. **Watch swap, not just "used."** `free -g`'s `swap` column and `vmstat 1`'s `si`/`so` columns (swap
   in/out, KB/s) tell you whether the box is actually under pressure. A shared/desktop host leaves much
   less than the ~37 GB headroom measured above — tight enough, in one real run here, to push ~13 GB
   into swap with active swap-in traffic, even though no single container failed to start.

If you swap in a bigger chat model (e.g. this project's NVFP4-quantized 27B default), redo this
measurement — its footprint is a different shape (less raw weight, more room used by KV cache at a
given `--max-model-len`) and may leave much less headroom; lower `VLLM_GPU_MEMORY_UTILIZATION` if the
chat engine fails to start, if `nvidia-smi` shows the total creeping close to the box's full pool, or if
you see swap climbing per the note above.

## 3. Confirm each one still works, concurrently

```bash
# Gateway -> chat LLM
uv run uvicorn app.main:app --port 9100 &
curl http://127.0.0.1:9100/v1/chat/completions -X POST -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.5-9B","messages":[{"role":"user","content":"Say OK."}],"max_tokens":10,"temperature":0}'

# Embedder
curl -X POST http://127.0.0.1:8010/v1/embeddings -H "Content-Type: application/json" \
  -d '{"model":"nvidia/Nemotron-3.5-Embed-8B-BF16","input":["query: test"],"add_special_tokens":false}'

# Reranker
curl -X POST http://127.0.0.1:8011/classify -H "Content-Type: application/json" \
  -d '{"model":"nvidia/Nemotron-3.5-Rerank-8B-BF16","messages":[{"role":"query","content":[{"type":"text","text":"q"}]},{"role":"document","content":[{"type":"text","text":"d"}]}],"add_special_tokens":false,"use_activation":false}'

# Parser (a real request needs a page image: see Tutorial 4, step 2)
curl http://127.0.0.1:8012/v1/models
```

Each should return a normal response — the point of this step is confirming none of the four degraded
or crashed once all four were sharing the memory pool, not just that each one came up individually.

## 4. Clean up

To free memory from one service without touching the others — e.g. after confirming all four work and
you only need the chat LLM for now — stop it by name; each container was started with `--rm`, so
stopping it also removes it, no extra step needed:

```bash
docker stop aie-local-llm-nemotron-parse    # parser (8012)
docker stop aie-local-llm-nemotron-embed    # embedder (8010)
docker stop aie-local-llm-nemotron-rerank   # reranker (8011)
docker stop aie-local-llm-vllm              # chat LLM (8000)
```

Recheck `docker ps --format '{{.Names}}'` and the memory budget (step 2) after each one if you're
freeing memory for a specific reason, e.g. before raising another service's
`--gpu-memory-utilization`.

To stop everything at once instead:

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
| All four containers start fine, but `free -g`'s `swap` column is nonzero and `vmstat 1`'s `si`/`so` columns show ongoing traffic | Real headroom is smaller than the ~37 GB measured on a quiet box — common on a desktop/shared host with a GUI session or other local services also running (see step 2) | Close other apps, stop a service you're not using, or lower one or more `--gpu-memory-utilization` values; re-check `vmstat` after |
| Chat LLM's response in step 3 is long and full of `<think>...</think>` reasoning text | Launched without the `--reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking":false}'` flags from step 1 | Relaunch with those flags (step 1); raising `max_tokens` instead just returns a longer version of the same reasoning |

## Next step

Revisit [Tutorial 1](tutorial-1-run-a-local-llm.md), [Tutorial 2](tutorial-2-embedding-model.md),
[Tutorial 3](tutorial-3-reranking-model.md), or [Tutorial 4](tutorial-4-document-parsing-model.md) for
each service's own request/response details.
