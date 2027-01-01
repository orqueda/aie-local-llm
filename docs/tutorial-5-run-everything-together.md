# Tutorial 5: Run the LLM, embedder, reranker, and parser together

This walks through launching all four hosted models at once — the chat LLM (Tutorial 1) plus the
embedder, reranker, and parser (Tutorials 2-4) — on one DGX Spark, and budgeting the shared unified
memory pool across them so none of the four fails to start.

Each one is still its own independent container; nothing here changes that. What this
tutorial covers is *memory headroom* when running several at once. `config/models.yaml` states what each
model needs, and the launcher checks that against what is free before every start.

## 0. Prerequisites

Complete Tutorials 1-4 first (or at least skim them) — this tutorial doesn't re-explain each service's
request shape. It needs the four models on this machine; if you skipped a tutorial, this downloads what is
missing:

```bash
uv run python -m app.aux_models fetch parse embed-8b rerank-8b qwen3.5-9b
```

```bash
nvidia-smi          # confirm the GPU is visible
docker --version    # confirm Docker + the NVIDIA Container Toolkit are set up
free -g              # see total/available memory before starting anything
```

## 1. Check that they fit, then launch

```bash
cd aie-local-llm
uv run python -m app.aux_models check parse embed-8b rerank-8b qwen3.5-9b
```

Together they need 114.9 GiB, more than a 128 GB DGX Spark has free, so the check says they do not
fit. Two figures come down for this mix. The reranker is planned at 29 GiB, what it takes for requests of 64
pairs; with all four busy as in step 2 it peaked at about 22 GB, so plan it at 22 GiB. The chat model gets
33 GiB instead of 35, which leaves its KV cache less room. The total is then 105.9 GiB:

```bash
uv run python -m app.aux_models up parse embed-8b
uv run python -m app.aux_models up rerank-8b --memory 22
uv run python -m app.aux_models up qwen3.5-9b --memory 33
uv run python -m app.aux_models status
```

Started after the other three, the chat model had room for 12 requests of the full 32,768 tokens at once. That
number varies with what else is going on as it loads: started first, at the same 33 GiB, it had room for 9.

Keep the reranker's requests small in this setup: requests of 64 pairs can take it to about 28 GiB, more
than it is planned at here. To send those, stop another model first.

The launcher starts them one after another, waiting for each to answer before the next. This isn't just
tidiness — each engine measures how much memory is *actually* free on the device at the moment it starts
(not just its own fraction in isolation), so a sequential launch gives each one an accurate picture of
what's already spoken for.

Optional: watch the running total in a second terminal while you launch each one, so you see the
headroom shrink in real time rather than only checking at the end.
`nvidia-smi --query-gpu=memory.total` reports `N/A` on this unified-memory hardware, so read
`/proc/meminfo` directly instead:

```bash
watch -n1 "awk '/MemTotal/{t=\$2}/MemAvailable/{a=\$2}END{printf \"Used: %.1f GB / %.1f GB\n\",(t-a)/1048576,t/1048576}' /proc/meminfo"
```

As in [Tutorial 1](tutorial-1-run-a-local-llm.md#1-launch-vllm-with-this-model),
`Qwen/Qwen3.5-9B` starts with thinking off.

Confirm all four are up. None lists a port, since each listens on a Unix socket and has no network:

```bash
docker ps --format '{{.Names}} {{.Ports}}'
```

## 2. Check the real memory budget

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv   # per-process breakdown
cat /proc/meminfo | awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{printf "Used: %.1f GB / %.1f GB\n",(t-a)/1048576,t/1048576}'   # box-wide total
```

Measured on a DGX Spark with a desktop session and an editor open (6.3 GiB in use and 2.1 GiB already in swap
before the first start), with the settings of step 1. "Under load" means all four services busy at the same time
for 4 minutes: batches of 64 passages to the embedder and of 32 pairs to the reranker, with some inputs of about
20,000 tokens, 32 pages in flight to the parser, and 64 chat requests in flight, some of about 20,000 tokens.

| Service | GPU memory at rest | Peak with all four under load |
|:--|--:|--:|
| Parser | 3.9 GB | 4.6 GB |
| Embedder | 17.1 GB | 23.7 GB |
| Reranker | 17.1 GB | 21.7 GB |
| Chat LLM | 32.9 GB | 33.6 GB |
| **Sum of the four** | **71.0 GB** | **83.6 GB** |
| **Box-wide, `/proc/meminfo`** | **91.0 of 121.7 GB** | **101.6 of 121.7 GB** |

GPU figures are `nvidia-smi`'s MiB / 1,000, as in [Benchmarking](benchmarking.md). The `/proc/meminfo` command
above divides by 1,024 twice, so its "GB" is GiB, which is why the two totals are not directly comparable.

That leaves **about 31 GiB free at rest and 20 GiB under load**. No request failed. The reranker has reached a
higher peak on its own, with requests of 64 pairs (28.8 GB); if it did that here, about 13 GiB would remain.
That last figure is an estimate, not a measurement. Image inputs, the other checkpoints and runs longer than a
few minutes were not load-tested.

**Which figure to change.** `gpu_gib` (or `--memory` for one start) sets `--gpu-memory-utilization`, which
sizes vLLM's KV cache. The chat model has one, so its figure decides how much it holds: at the default 35 GiB
Qwen3.5-9B has room for about 371,000 cached tokens, or 11 requests of the full 32,768. The embedder and
reranker have no KV cache, so their fraction does not limit what they use: with `0.1`, less than they hold at
rest, both started and grew under load as far as they do at `0.3`. To make room, give the chat model less
(`up qwen3.5-9b --memory 30`), send smaller batches, or stop a service.

**Two things that `nvidia-smi --query-compute-apps` alone won't show you:**

1. **Summing its rows undercounts the real total.** The engines also use ordinary host memory, and so does
   everything else on the box: above, `/proc/meminfo` rose by 85 GiB from before the first start to all four
   at rest, about 15 GiB more than the four GPU rows together. Trust the `/proc/meminfo` number for real
   headroom.
2. **Watch swap, not just "used."** `free -g`'s `swap` row and `vmstat 1`'s `si`/`so` columns (swap in/out,
   KB/s) tell you whether the box is under pressure. In the run above, swap rose from 2.1 to 4.6 GiB while the
   four started and to 7.3 GiB under load. With the load over, next to nothing was swapping in or out and all
   four containers were still running: idle parts of the server processes had been paged out. A one-off step
   like that is different from swap that keeps growing: if it does, stop a service.

If you swap in a bigger chat model (such as `qwen3.8-27b`), run `check` with its name and repeat this
measurement — its footprint is a different shape (less raw weight, more room used by KV cache at a given
`--max-model-len`) and may leave much less headroom; give it less memory if it fails to start, if
`nvidia-smi` shows the total creeping close to the box's full pool, or if you see swap climbing per the note
above.

## 3. Confirm each one still works, concurrently

```bash
# Gateway -> chat LLM (it serves the other three too: see docs/gateway.md)
uv run python -m app &
curl http://127.0.0.1:9100/v1/chat/completions -X POST -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.5-9B","messages":[{"role":"user","content":"Say OK."}],"max_tokens":10,"temperature":0}'

S=~/.cache/aie-local-llm-sockets   # one directory per model, holding its socket

# Embedder
curl --unix-socket $S/embed-8b/server.sock -X POST http://localhost/v1/embeddings -H "Content-Type: application/json" \
  -d '{"model":"nvidia/Nemotron-3.5-Embed-8B-BF16","input":["query: test"],"add_special_tokens":false}'

# Reranker
curl --unix-socket $S/rerank-8b/server.sock -X POST http://localhost/classify -H "Content-Type: application/json" \
  -d '{"model":"nvidia/Nemotron-3.5-Rerank-8B-BF16","messages":[{"role":"query","content":[{"type":"text","text":"q"}]},{"role":"document","content":[{"type":"text","text":"d"}]}],"add_special_tokens":false,"use_activation":false}'

# Parser (a real request needs a page image: see Tutorial 4, step 2)
curl --unix-socket $S/parse/server.sock http://localhost/v1/models
```

Each should return a normal response — the point of this step is confirming none of the four degraded
or crashed once all four were sharing the memory pool, not just that each one came up individually.

## 4. Clean up

To free memory from one service without touching the others — e.g. after confirming all four work and
you only need the chat LLM for now — stop it by name; `down` also removes the container:

```bash
uv run python -m app.aux_models down parse        # parser
uv run python -m app.aux_models down embed-8b     # embedder
uv run python -m app.aux_models down rerank-8b    # reranker
uv run python -m app.aux_models down qwen3.5-9b   # chat LLM
```

Recheck `uv run python -m app.aux_models check` (free memory and what runs) after each one if you're
freeing memory for a specific reason, e.g. before giving another model more.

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
| `up` says `not started` ... `does not fit` | Less memory is free than the four need | Stop what the verdict names, or give the chat model less with `--memory` |
| A later container exits right after starting, logs mention KV cache / available memory | Memory was taken after the check, a figure in `config/models.yaml` is too low, or `--force` was used | Give the chat model less with `--memory` and retry (step 2 says why not the embedder or reranker) |
| `nvidia-smi --query-compute-apps` total is close to the full pool with nothing obviously wrong yet | Little headroom left for host OS / other local services on this box | Stop a service you're not actively using, or give the chat model less memory |
| Everything starts, but the chat LLM is slower under load, or refuses long requests | The KV cache is too small for that many long requests | Raise its `--memory` if there's still headroom per step 2, or lower `--max-model-len` |
| One container fails to start with the others already running, but starts fine alone | Confirms a genuine budget conflict, not a config error | Stop everything (`bash docker/stop.sh`), relaunch as in step 1, and compare with `check` |
| All four containers start fine, but swap in `free -g` keeps growing, or `vmstat 1`'s `si`/`so` columns show sustained traffic | Less memory is free than in step 2 — more is running on this host than in that measurement | Close other apps, stop a service you're not using, or give the chat model less memory; re-check `vmstat` after |
| Chat LLM's response in step 3 is slow, or cut off before the answer | Thinking is on (`VLLM_EXTRA_ARGS`, or another reasoning model) | Relaunch the chat LLM without the override (step 1) |

## Next step

Revisit [Tutorial 1](tutorial-1-run-a-local-llm.md), [Tutorial 2](tutorial-2-embedding-model.md),
[Tutorial 3](tutorial-3-reranking-model.md), or [Tutorial 4](tutorial-4-document-parsing-model.md) for
each service's own request/response details.
