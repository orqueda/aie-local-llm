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

Measured on a DGX Spark with a desktop session and an editor open (5.8 GB in use and 1.7 GB already in swap
before the first start), with each script's default `--gpu-memory-utilization` (parse `0.04`, embed `0.3`,
rerank `0.3`, vLLM chat `0.3`) and `Qwen/Qwen3.5-9B` as the chat model. "Under load" means all four services
busy at the same time: large batches and inputs close to 32,000 tokens to the embedder and reranker, 32 pages
in flight to the parser, and 64 chat requests in flight.

| Service | GPU memory at rest | Peak with all four under load |
|:--|--:|--:|
| Parser | 3.4 GB | 4.2 GB |
| Embedder | 17.1 GB | 23.5 GB |
| Reranker | 17.1 GB | 21.7 GB |
| Chat LLM | 34.9 GB | 35.7 GB |
| **Sum of the four** | **72.5 GB** | **85.0 GB** |
| **Box-wide, `/proc/meminfo`** | **94.2 of 121.7 GB** | **105.5 of 121.7 GB** |

GPU figures are `nvidia-smi`'s MiB / 1,000, as in [Benchmarking](benchmarking.md). The `/proc/meminfo` command
above divides by 1,024 twice, so its "GB" is GiB, which is why the two totals are not directly comparable.

That leaves **about 27 GB free at rest and 16 GB under load**. No request failed. The embedder and reranker
have reached higher peaks on their own (25.4 and 28.8 GB); if both happened here, about 8 GB would remain.
That last figure is an estimate, not a measurement. Image inputs, the other profiles and runs longer than ten
minutes were not load-tested.

**Which fraction to change.** `--gpu-memory-utilization` sizes vLLM's KV cache. The chat LLM has one, so its
fraction decides how much it holds: `0.3` gives Qwen3.5-9B room for about 281,000 cached tokens, or 68
requests of 4,096 tokens, and holds 12 GB less than `0.4`. The embedder and reranker have no KV cache, so
their fraction does not limit what they use: with `0.1`, less than they hold at rest, both started and grew
under load as far as they do at `0.3`. To make room, lower `VLLM_GPU_MEMORY_UTILIZATION`, send smaller
batches, or stop a service.

**Two things that `nvidia-smi --query-compute-apps` alone won't show you:**

1. **Summing its rows undercounts the real total.** The engines also use ordinary host memory, and so does
   everything else on the box: above, `/proc/meminfo` rose by 88 GiB from before the first start to all four
   at rest, about 18 GiB more than the four GPU rows together. Trust the `/proc/meminfo` number for real
   headroom.
2. **Watch swap, not just "used."** `free -g`'s `swap` row and `vmstat 1`'s `si`/`so` columns (swap in/out,
   KB/s) tell you whether the box is under pressure. In the run above, swap rose from 1.7 to 3.3 GB during the
   chat LLM's start and the first minutes of load, then stayed there, with all four containers healthy. A
   one-off step like that is different from swap that keeps growing: if it does, stop a service.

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
| A later container exits right after starting, logs mention KV cache / available memory | Launched out of order, or a model bigger than this tutorial's example pushed the cumulative total over the pool | Launch smallest/most memory-predictable first (step 1); lower `VLLM_GPU_MEMORY_UTILIZATION` and retry (step 2 says why not the embedder's or reranker's) |
| `nvidia-smi --query-compute-apps` total is close to the full pool with nothing obviously wrong yet | Little headroom left for host OS / other local services on this box | Stop a service you're not actively using, or lower `VLLM_GPU_MEMORY_UTILIZATION` |
| Everything starts, but the chat LLM is slower or drops `max_model_len` | Less KV-cache budget than when it runs alone, since the other three models already claimed part of the pool | Expected trade-off of running concurrently; raise `VLLM_GPU_MEMORY_UTILIZATION` if there's still headroom per step 2, or lower `VLLM_MAX_MODEL_LEN` |
| One container fails to start with the others already running, but starts fine alone | Confirms a genuine budget conflict, not a config error | Stop everything (`bash docker/stop.sh`), relaunch in the order from step 1, re-measure after each one |
| All four containers start fine, but swap in `free -g` keeps growing, or `vmstat 1`'s `si`/`so` columns show sustained traffic | Less memory is free than in step 2 — more is running on this host than in that measurement | Close other apps, stop a service you're not using, or lower `VLLM_GPU_MEMORY_UTILIZATION`; re-check `vmstat` after |
| Chat LLM's response in step 3 is long and full of `<think>...</think>` reasoning text | Launched without the `--reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking":false}'` flags from step 1 | Relaunch with those flags (step 1); raising `max_tokens` instead just returns a longer version of the same reasoning |

## Next step

Revisit [Tutorial 1](tutorial-1-run-a-local-llm.md), [Tutorial 2](tutorial-2-embedding-model.md),
[Tutorial 3](tutorial-3-reranking-model.md), or [Tutorial 4](tutorial-4-document-parsing-model.md) for
each service's own request/response details.
