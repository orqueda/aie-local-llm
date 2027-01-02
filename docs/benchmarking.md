# Benchmarking inference engines

`bench/serve_bench.py` measures the chat LLM engine through its OpenAI-compatible API, so the same
command works for vLLM, SGLang, llama.cpp and anything else that speaks `/v1/chat/completions`. All
prompts are synthetic (generated log-like lines from a fixed seed); nothing real is sent or stored.
For the embedder, reranker, and parser instead, see
["Benchmarking the embedder, reranker, and parser"](#benchmarking-the-embedder-reranker-and-parser)
below.

## What it measures

| Test | What it does | Reported as |
|:--|:--|:--|
| `decode` | 3 streaming requests of 256 tokens (`ignore_eos`), after a warm-up | median decode tokens/s, excluding the first token |
| `concurrency` | `--concurrency` (default 2) streams at once | mean per-stream tokens/s and aggregate tokens/s |
| `prefill` | one request per length in `--prefill-lengths`, each with a unique first line so a prefix cache cannot serve it | time to first token (TTFT) and prompt tokens/s |
| `tools` | one request with 3 tools that asks for all three to be called in parallel | pass if each tool is called exactly once with arguments that match its JSON schema |
| `json` | 3 requests with `response_format: {type: json_schema, strict: true}` | pass rate; output is validated against the schema |

Thinking-capable models are measured with thinking off by default (`chat_template_kwargs:
{"enable_thinking": false}`); add `--thinking` to run `tools` and `json` with thinking on. With
thinking on, `tools`/`json` requests get `--thinking-max-tokens` (default 8192) instead of the normal
1024, since part of the budget goes to the `<think>` block before any tool call or JSON content.

## Workflow

The benchmark tools call a server on its port. Models are on a
[Unix socket](../README.md#servers-without-a-network) unless started with `--tcp`, so the commands below pass
it.

```bash
# 1. Optional: drop the model's files from the page cache so the load is a true cold start.
uv run python bench/serve_bench.py evict ~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8

# 2. Start an engine and time it until /v1/models answers.
t0=$(date +%s.%N)
VLLM_MODEL=Qwen/Qwen3.8-27B-FP8 VLLM_MAX_MODEL_LEN=262144 VLLM_GPU_MEMORY_UTILIZATION=0.35 \
VLLM_EXTRA_ARGS="--kv-cache-dtype fp8 --reasoning-parser qwen3 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --language-model-only" \
  bash docker/vllm/run.sh --tcp
uv run python bench/serve_bench.py wait --base-url http://127.0.0.1:8000/v1 --started-at "$t0"

# 3. Run the suite. Results go to bench/results/<label>.json and a row in bench/results/results.csv.
uv run python bench/serve_bench.py run --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3.8-27B-FP8 --label vllm-fp8 --container aie-local-llm-qwen3.8-27b-fp8 \
  --prefill-lengths 8192,32768,131072,250000

bash docker/stop.sh
```

To reproduce the MTP result below, add `VLLM_MTP_TOKENS=3` and lower `--max-num-seqs` (via
`VLLM_EXTRA_ARGS`) and `VLLM_MAX_MODEL_LEN`, since MTP's linear-attention state cache needs more
headroom per sequence than the default `--max-num-seqs` leaves at this memory fraction. This checkpoint is
in `config/models.yaml`, so it starts with that entry's flags, on its port (8005):

```bash
VLLM_MODEL=nvidia/Qwen3.8-27B-NVFP4 VLLM_MAX_MODEL_LEN=196608 VLLM_GPU_MEMORY_UTILIZATION=0.35 \
VLLM_MTP_TOKENS=3 \
VLLM_EXTRA_ARGS="--kv-cache-dtype fp8 --reasoning-parser qwen3 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --language-model-only --max-num-seqs 8" \
  bash docker/vllm/run.sh --tcp
```

Record the memory setting (`--gpu-memory-utilization`, `--mem-fraction-static` or llama.cpp's
`--ctx-size`) with every result: it decides how much context fits. `docker stats` does not include
memory allocated on the GPU, so the script also records `free -m` and, where the kernel exposes it,
memory pressure from `/proc/pressure/memory` (`psi_memory` in the result JSON, `psi_some_avg10` in
`results.csv`) before and after each run.

For a live dashboard while a longer benchmark runs — on this DGX Spark or any other NVIDIA GPU system
this repo gets deployed to — see [nv-monitor](https://github.com/wentbackward/nv-monitor): a dependency-
free TUI/Prometheus exporter with GPU process-level memory breakdown and DGX Spark unified-memory
awareness. Not required for `bench/serve_bench.py` itself, which records what it needs on its own.

## Results: Qwen3.8-27B on DGX Spark (November 2026)

Setup: one DGX Spark (GB10, 128 GB unified memory, 273 GB/s), images pinned as in `docker/`, model
`Qwen/Qwen3.8-27B` in the variants below, an 8-bit KV cache everywhere (`fp8` / `fp8_e4m3` / `q8_0`),
memory fraction 0.35 for vLLM and SGLang (about 42 GB of the pool), thinking off unless noted, seed 1234.
Cold load means the model files were evicted from the page cache first.

The b12199 rows used the GGUF files published at the time. The v1.2.0 row (January 2027) is the catalogue's
llama.cpp image and its newer upload of the Q8_0 file, so it differs in both. It was run with the same context
and KV cache settings, which took 35.6 GiB of GPU memory:

```bash
LLAMACPP_MAX_MODEL_LEN=262144 LLAMACPP_EXTRA_ARGS="--parallel 2 --cache-type-k q8_0 --cache-type-v q8_0" \
  bash docker/llamacpp/run.sh --tcp --memory 42
```

Single-stream decode is bounded by memory bandwidth divided by the weight size: about 9-10 tokens/s
for the 8-bit variants and 12-14 tokens/s for the 4-bit ones.

| Engine | Weights | Cold load | Max context at 0.35 | Decode tok/s | 2 streams: per stream / total | Prefill tok/s at 8K / 32K | TTFT at ~128K | Tools | JSON |
|:--|:--|--:|:--|--:|:--|:--|--:|:-:|:-:|
| vLLM 0.32.0 | FP8 (Qwen) | 403 s | 262,144 (405K-token pool) | 8.15 | 8.22 / 16.4 | 1,994 / 1,725 | 124 s | pass | 3/3 |
| vLLM 0.32.0 | NVFP4 (NVIDIA) | 371 s | 262,144 (574K-token pool) | **12.32** | 11.89 / 23.7 | **2,818 / 2,279** | 106 s | pass | 3/3 |
| vLLM 0.31 (NVIDIA NGC 26.10) | NVFP4 (NVIDIA) | 281 s | 262,144 (434K-token pool) | 12.08 | 11.66 / 23.2 | 2,814 / 2,285 | 104 s | pass | 3/3 |
| SGLang 0.5.23 | FP8 (Qwen) | 509 s | 134,318-token pool | 7.95 | 8.07 / 16.1 | 860 / 797 | 189 s (120K) | pass | 3/3 |
| llama.cpp b12199 | GGUF Q8_0 | **31 s** | 131,072 per slot, 2 slots | 8.07 | 7.81 / 15.5 | 858 / 805 | 192 s (120K) | pass | 3/3 |
| llama.cpp b12199 | GGUF Q4_K_M | **21 s** | 131,072 per slot, 2 slots | 11.57 | 10.92 / 21.5 | 945 / 890 | 176 s (120K) | pass | 3/3 |
| llama.cpp v1.2.0 | GGUF Q8_0 | 30 s | 131,072 per slot, 2 slots | 7.77 | 8.16 / 16.2 | 1,055 / 966 | 176 s (120K) | pass | 3/3 |
| vLLM 0.32.0 + LMCache | NVFP4 (NVIDIA) | fails to start (see below) | | | | | | | |
| vLLM 0.32.0 + MTP (n=3) | NVFP4 (NVIDIA) | 368 s | 196,608¹ | **23.1** | 23.79 / 43.9 | 2,735 / 2,126 | not run² | pass | 3/3 |

Observations:

- All engines reach 80-90% of the bandwidth ceiling for decode; the engine matters much more for
  **prefill**, where vLLM is 2-3x faster than SGLang and llama.cpp at the settings above.
- Qwen3.8's hybrid attention keeps a KV cache in only 16 of its 64 layers (64 KiB per token in 16-bit),
  so the full 262K context fits in a single 42 GB budget with vLLM. SGLang reserved more of the same
  budget for the linear-attention state and could offer only a 134K-token pool.
- llama.cpp loads an order of magnitude faster (no compilation or CUDA graph capture) and is a good fit
  for quick model swaps; vLLM and SGLang take 6-8 minutes to become ready from a cold cache.
- With thinking on and the old 4096-token budget, a JSON request could spend most of it on reasoning
  and get truncated mid-output (`vllm-0.32.0-nvfp4-thinking.json`: 2/3 passed, `finish_reason=length`).
  Raising the thinking budget to 8192 (`--thinking-max-tokens`, now the default) fixed it: re-run on
  the same model and settings passed 3/3
  ([`vllm-0.32.0-nvfp4-thinking-fixed.json`](../bench/results/vllm-0.32.0-nvfp4-thinking-fixed.json)).
  `reasoning_effort` wasn't pursued as an alternative — Qwen3's vLLM chat template reads
  `enable_thinking`, not the OpenAI-style `reasoning_effort` field, so there's no evidence vLLM
  actually honors it for this model.
- The upstream `vllm/vllm-openai:v0.32.0` image already includes LMCache 0.5.6, so
  `docker/vllm-lmcache/run.sh` uses it directly, as two containers: vLLM, and an LMCache server
  (`lmcache server`) that vLLM reaches with `LMCacheMPConnector`.
- **Do not use LMCache's in-process connector (`LMCacheConnectorV1`) with this vLLM.** It starts and answers, but
  what it loads back is wrong ([LMCache issue 4463](https://github.com/LMCache/LMCache/issues/4463); the
  project is [deprecating in-process mode](https://github.com/LMCache/LMCache/issues/6156)). In a test with
  `qwen2.5-3b-lmcache` (32 prompts of about 3,100 tokens, temperature 0), none of the answers loaded from it
  matched the first ones over 30 tokens, though the text still read normally. With Qwen3.8 it fails at startup
  (the table's LMCache row).
- **Caches loaded from the LMCache server are exact** (January 2027). 32 prompts of 3,080 tokens were answered
  from vLLM's own cache, pushed out of it by other requests, and answered again from LMCache: all 32 gave the same
  tokens and log probabilities over 30 tokens. Both caches reuse 3,072 tokens of such a prompt, so the two runs
  compute the same part. Where the reused lengths differ, answers can differ slightly, as they can between any two
  runs that batch the work differently.
- **Qwen3.8-27B also works with the LMCache server**, with a chunk size that is a multiple of its block of 784
  tokens (`cache_server.chunk_size`; the default of 256 stops vLLM at startup). 32 of 32 prompts loaded from it
  matched the ones computed. Its cached state is large: a 40 GiB cache kept fewer than 128 prompts of 3,080 tokens.
  No entry in `config/models.yaml` sets this up.
- NVIDIA's NGC vLLM container loads the same weights about 7x faster (20 s vs 143 s) and is ready 90 s
  sooner; at runtime it matches upstream vLLM.
- With 250K-token prompts, vLLM's TTFT is 350 s (FP8) and 312 s (NVFP4).
- At ~120K tokens, Q4_K_M's TTFT (176 s) beats Q8_0's (192 s) by about the same margin as their
  prefill tok/s difference (945 vs 858 tok/s at 8K), i.e. consistent with Q4_K_M's smaller weights
  rather than a difference in context handling; both remain well behind vLLM's TTFT at a
  comparable prompt length (106-124 s at ~130K on the NVFP4/FP8 builds above).
- **Multi-token prediction (MTP) roughly doubles decode throughput** on the NVFP4 build:
  `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` took single-stream decode from
  12.32 to 23.1 tok/s (+87%) and 2-stream aggregate from 23.7 to 43.9 tok/s (+85%), with tools and JSON
  still passing. `n=3` matches vLLM's own published default for this model; a third-party report of
  `n=5` reaching slightly higher single-stream throughput but failing under concurrency on a different
  build was enough reason to not chase it here. ¹MTP needs extra memory for the linear-attention state
  cache: at memory fraction 0.35, the default `--max-num-seqs` of 256 exceeds the ~140-block state-cache
  limit and vLLM auto-caps context to ~204,800; explicitly setting `--max-num-seqs 8` and
  `--max-model-len 196608` avoided that. ²The 250K-token prefill case was skipped because it exceeds
  this reduced context window (confirmed by a clean 400 from the server, not a crash) — the actual
  context-length cost of enabling MTP at this memory fraction. Full result:
  [`bench/results/vllm-0.32.0-nvfp4-mtp3.json`](../bench/results/vllm-0.32.0-nvfp4-mtp3.json).

Raw results: [`bench/results/`](../bench/results/) (one JSON file per run plus `results.csv`).

## Benchmarking the embedder, reranker, and parser

`bench/aux_bench.py` measures the three standalone services from
[Tutorials 2-4](tutorial-2-embedding-model.md). All data is synthetic; nothing real is sent or stored.

Each run produces:

- **Throughput and latency:** items/s, tokens/s and p50/p95 latency per grid cell, as the median of
  `--repeats` runs (default 3) with the lowest and highest rate.
- **Quality on a labelled set:** `embed` and `rerank` rank 96 passages for 30 queries with known
  answers (`bench/data/relevance.json`) and report recall@1, recall@5, MRR and nDCG@10. The queries avoid
  their answer's wording, and each has near misses that differ in one number, name, time or condition.
  `parse` reads 12 pages (`bench/data/parse_pages.json`): clean ones, then small print, dense tables,
  three columns and scan-like effects (fading, skew, blur, JPEG). It reports the character error rate
  against the known text, which counts a block written out of order as wrong, and the share of words
  missed and added, which ignores order. No pass/fail thresholds are applied.
- **What was measured:** image digest, vLLM version, model revision, server flags, load time and the
  container's GPU memory, which `docker stats` does not show.

Requests use each model's own format: `query: `/`passage: ` prefixes for `embed`, the model's chat
template for batched `rerank` pairs, and the control-token task prompt for `parse`. A truncated page is
counted and left out of the rates and error figures.

```bash
# Start the models with a port for the tool.
uv run python -m app.aux_models up embed-8b rerank-8b parse --tcp

# Embedder (Tutorial 2), on 127.0.0.1:8010
uv run python bench/aux_bench.py embed \
  --base-url http://127.0.0.1:8010/v1 --model nvidia/Nemotron-3.5-Embed-8B-BF16 \
  --label embed-8b-bf16 --container aie-local-llm-embed-8b

# Reranker (Tutorial 3), on 127.0.0.1:8011. Batched pairs are rendered with the chat template the
# running server was started with, as the launcher generated it (--chat-template to point elsewhere).
uv run python bench/aux_bench.py rerank \
  --base-url http://127.0.0.1:8011/v1 --model nvidia/Nemotron-3.5-Rerank-8B-BF16 \
  --label rerank-8b-bf16 --container aie-local-llm-rerank-8b

# Parser (Tutorial 4), on 127.0.0.1:8012. --parse-image renders the synthetic pages with that image's
# Pillow, in a short-lived container without network access.
uv run python bench/aux_bench.py parse \
  --base-url http://127.0.0.1:8012/v1 --model nvidia/Nemotron-3.5-Parse \
  --label parse --container aie-local-llm-parse \
  --parse-image vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e
```

The full `embed` grid with 3 repeats can take more than 10 minutes. To shorten a run, split it with
`--batch-sizes 1,16` and `--batch-sizes 64,128`, with a different `--label` for each, or drop batch 128,
which adds no throughput.

### Comparing a candidate with a reference

Save a reference from the current service, swap in the candidate, then compare. `--equivalence-only`
skips the throughput grid.

```bash
uv run python bench/aux_bench.py embed --base-url ... --model ... --container ... --label ref \
  --equivalence-only --save-reference bench/results/references/embed.json
# ... relaunch the service with the candidate checkpoint or settings ...
uv run python bench/aux_bench.py embed --base-url ... --model ... --container ... --label candidate \
  --compare-reference bench/results/references/embed.json
```

`embed` and `rerank` compare rankings per query (Spearman correlation and top-5 overlap), so models
with different output dimensions or score scales can be compared; `embed` adds per-item cosine
similarity when the dimensions match. `parse` compares on the reference's own page images. Each
comparison also shows the reference's labelled scores next to the candidate's.

`rerank` reports the score difference between batched and single-pair requests
(`batched_vs_single`); check it before using batched requests. `embed` reports how `/v1/embeddings`
with a manual prefix compares with `/v2/embed` and `input_type` (`input_type_check`).

### Results on DGX Spark

Setup: one DGX Spark (GB10), BF16 8B embedder and reranker (vLLM 0.34.0, memory fraction 0.3) and the
parser (vLLM 0.33.0), synthetic data, 3 repeats per cell, one service under load at a time (any others
already running were idle; no chat LLM). The `parse` rows below were measured at memory fraction 0.03,
penalty 1.1 and without the draft model, the defaults at the time; see "Parser settings" for the current
ones.

| Service | Setting | Throughput | Latency p50 / p95 |
|:--|:--|:--|:--|
| `embed` | batch 1, 1 in flight | 10.0 passages/s | 0.10 / 0.10 s |
| `embed` | batch 16, 1 in flight | 20.0 passages/s | 0.80 / 0.84 s |
| `embed` | batch 16, 4 in flight | 22.0 passages/s (~4,820 tok/s) | 2.9 / 3.0 s |
| `embed` | batch 16, 16 in flight | 22.4 passages/s (~4,900 tok/s) | 6.9 / 11.5 s |
| `rerank` | 1 pair per request, 1 in flight | 9.9 pairs/s | 0.10 / 0.10 s |
| `rerank` | 1 pair per request, 32 in flight | 20.6 pairs/s (~4,780 tok/s) | 1.56 / 1.61 s |
| `rerank` | 8 pairs per request, 4 in flight | 21.0 pairs/s | 1.52 / 1.57 s |
| `parse` | 1 in flight | 0.53 pages/s | 1.9 / 1.9 s |
| `parse` | 8 in flight | 1.95 pages/s | 4.1 / 4.3 s |
| `parse` | 16 in flight | 2.45 pages/s (~1,490 output tok/s) | 6.5 / 9.1 s |
| `parse` | 32 in flight | 2.32 pages/s | 12.6 / 20.9 s |

| Service | Load time | GPU memory at rest | Highest seen after load |
|:--|--:|--:|--:|
| `embed` | 78 s | 17.3 GB | 25.4 GB |
| `rerank` | 72 s | 17.3 GB | 28.8 GB |
| `parse` | 123 s | 2.8 GB | 3.4 GB |

(GB here is MiB / 1,000, as in the tutorials. "Highest seen" covers all runs, including vLLM 0.32.0 and
requests of 64 pairs; budget for it.)

Observations:

- The BF16 8B `embed` and `rerank` are compute-bound: larger batches or more requests in flight stop
  helping at about 22 passages/s and 21 pairs/s, while latency keeps rising.
- vLLM 0.34.0 and 0.32.0 gave the same scores and, within a few percent, the same speed. Between two
  starts of one server, BF16 speed also moved by a few percent, and by up to 13% for `rerank` at 1 in
  flight.
- `parse` peaks at 16 in flight; at 32 its KV cache is over 90% full and throughput dips.
- Batched `rerank` pairs used the same token count as single requests and scored within 0.018 (on 32
  pairs with logits from about -4 to -0.6). Single requests sent concurrently differ from sequential ones by the same
  amount, so this comes from how the engine batches.
- Manual prefixes on `/v1/embeddings` matched `/v2/embed` (cosine 1.0) when control strings were
  escaped; without escaping, text containing them dropped as low as 0.37.

Quality of the same checkpoints on the labelled data, and each compared with its own saved reference
(`bench/results/references/`). These figures are for the current data files, whose `dataset_sha256`
starts `d4f0751c` (queries and passages) and `54ec3d19` (pages). Speed runs made before the data was
made harder also carry quality scores, from the older and easier set; the `dataset_sha256` column of
`aux_results.csv` tells them apart.

| Service | Labelled set | Compared with itself |
|:--|:--|:--|
| `embed` | recall@1 0.90, recall@5 1.0, MRR 0.94, nDCG@10 0.95 | Spearman 1.0, top-5 overlap 1.0, cosine 1.0 |
| `rerank` | recall@1 0.93, recall@5 1.0, MRR 0.97, nDCG@10 0.98 | Spearman 1.0, top-5 overlap 1.0 |
| `parse` (draft model, penalty 1.0) | character error rate 0.11 (worst page 0.66); 0.4% of words missed, 0.4% added | text similarity 1.0 |

- The embedder and reranker ranked five queries wrongly at first place, each time putting a near miss
  from the same topic first. Most had a condition to apply (a child's age, a group size, an electric
  car) that the chosen passage ignores.
- The two worst `parse` pages by character error rate miss no words: the model wrote their tables after
  the body text. Read the error rate together with the word figures.
- The real `parse` errors left are on small print, where a few words and numbers are misread.
- A model can score slightly differently on another run, because scores depend on how the engine batches
  requests. For `rerank`, one comparison on an earlier data set gave a mean Spearman of 0.996.

### Smaller and quantized checkpoints

The embedder and reranker also come as 1B models and as NVFP4 (4-bit) checkpoints.
Each is an entry in `config/models.yaml` (`embed-8b`, `embed-8b-nvfp4`, `embed-1b`, `embed-1b-nvfp4`, and the
same four for `rerank-`; see
[Tutorial 2](tutorial-2-embedding-model.md#other-checkpoints) and
[Tutorial 3](tutorial-3-reranking-model.md#other-checkpoints)). All eight ran on
vLLM 0.34.0 at memory fraction 0.3, one at a time, with the server flags of each model card, 256
synthetic passages or pairs of about 200 words and 3 repeats per cell. Each was started once.

Speed in passages/s (`embed`) and pairs/s (`rerank`), with p50 latency at 1 in flight:

| Checkpoint | 1 per request, 1 in flight | 1 per request, 16 in flight | 16 per request, 1 in flight | 64 per request, 16 in flight |
|:--|:--|--:|--:|--:|
| Embed 8B BF16 | 10.0 (100 ms) | 20.6 | 20.0 | 22.4 |
| Embed 8B NVFP4 | 26.6 (38 ms) | 58.4 | 52.2 | 34.8 |
| Embed 1B BF16 | 50.3 (20 ms) | 156 | 136 | 165 |
| Embed 1B NVFP4 | 80.9 (12 ms) | 302 | 239 | 256 |

| Checkpoint | 1 per request, 1 in flight | 1 per request, 8 in flight | 1 per request, 32 in flight | 32 per request, 4 in flight |
|:--|:--|--:|--:|--:|
| Rerank 8B BF16 | 9.9 (101 ms) | 17.4 | 20.6 | 21.1 |
| Rerank 8B NVFP4 | 26.8 (37 ms) | 52.0 | 49.7 | 33.2 |
| Rerank 1B BF16 | 50.9 (20 ms) | 143 | 148 | 155 |
| Rerank 1B NVFP4 | 79.6 (13 ms) | 240 | 152 | 222 |

Size and memory:

| Checkpoint | Download | Load time, nothing cached | GPU memory at rest / after the grid |
|:--|--:|--:|:--|
| Embed 8B BF16 | 16.8 GB | 78 s | 17.3 / 24.6 GB |
| Embed 8B NVFP4 | 5.5 GB | 271 s | 6.6 / 17.6 GB |
| Embed 1B BF16 | 3.1 GB | 72 s | 3.7 / 7.9 GB |
| Embed 1B NVFP4 | 1.3 GB | 155 s | 5.4 / 5.6 GB |
| Rerank 8B BF16 | 16.8 GB | 72 s | 17.3 / 26.9 GB |
| Rerank 8B NVFP4 | 5.5 GB | 274 s | 6.6 / 17.6 GB |
| Rerank 1B BF16 | 3.1 GB | 67 s | 3.7 / 8.5 GB |
| Rerank 1B NVFP4 | 1.4 GB | 104 s | 2.4 / 5.2 GB |

Quality on the labelled set. "Top-5 shared" is how much of the BF16 8B model's top five the checkpoint
also puts in its top five, averaged over the 30 queries. One query is 0.033 of recall.

| Checkpoint | recall@1 | recall@5 | nDCG@10 | Top-5 shared |
|:--|--:|--:|--:|--:|
| Embed 8B BF16 | 0.90 | 1.00 | 0.954 | (reference) |
| Embed 8B NVFP4 | 0.87 | 1.00 | 0.942 | 0.96 |
| Embed 1B BF16 | 0.83 | 0.97 | 0.924 | 0.81 |
| Embed 1B NVFP4 | 0.80 | 0.97 | 0.908 | 0.84 |
| Rerank 8B BF16 | 0.93 | 1.00 | 0.975 | (reference) |
| Rerank 8B NVFP4 | 0.97 | 1.00 | 0.988 | 0.94 |
| Rerank 1B BF16 | 0.83 | 1.00 | 0.934 | 0.85 |
| Rerank 1B NVFP4 | 0.83 | 1.00 | 0.930 | 0.83 |

- **8B NVFP4** scores close to BF16 on this set and uses less memory. It is about 2.7 times faster for
  single requests, but the lead shrinks as requests get larger, so send small ones: the best rates were
  at 1 per request with 16 (`embed`) or 8 (`rerank`) in flight. Its first load takes about 4.5 minutes;
  see "Start-up" below for later ones.
- **1B** checkpoints are 7 to 13 times faster at their best and much smaller, but rank worse. A rough
  guide: 1B for development and quick runs, 8B where the results matter.
- **Rerank 1B NVFP4** slowed at 32 single requests in flight (p95 0.54 s); 8 in flight or batched
  requests avoid it.
- **Do not mix vectors** from different checkpoints in one index. 1B vectors have 2048 dimensions, not
  4096. 8B NVFP4 vectors for the same text have a mean cosine similarity of 0.986 (lowest 0.977) with
  BF16's; its model card calls the two interchangeable, so check retrieval on your own data before
  relying on that.
- A set of 30 queries can show that a checkpoint is worse. It cannot show that two close ones are equal.
  Scores also move a little between runs: the 1B BF16 reranker had nDCG@10 0.934 here and 0.946 on a
  later start, because one query's first two documents score 0.0002 apart.

### Start-up, text-only mode and CUDA graph sizes

The launcher keeps vLLM's compile cache and FlashInfer's kernel tuning in `~/.cache/aie-local-llm`
(about 190 MB after all these checkpoints; `cache_dir` in the config). Seconds from container start to ready:

| Checkpoint | `embed` first / later | `rerank` first / later |
|:--|--:|--:|
| 8B BF16 | 74 / 57 | 68 / 57 |
| 8B NVFP4 | 269 / 52 | 66 / 52 |
| 1B BF16 | 62 / 56 | 61 / 56 |
| 1B NVFP4 | 142 / 99 | 70 / 57 |

The parser took 147 s, then 129 s. The embedders ran first, so the rerankers' "first" starts already had
the tuned kernels of the same size; with nothing cached the 8B NVFP4 reranker took 274 s. Load times vary by
up to 30 s between starts. Results on the labelled set were the same with the cache.

- **`--text-only`** (no image input; BF16 8B `embed` and `rerank`): labelled results matched the reference
  as closely as with images on, speed was within 4%, and GPU memory was about 1 GB lower at rest (16.0
  against 17.1 GB) and 1 to 2 GB lower after a short grid. It is off by default.
- **Sparse CUDA graph sizes** (`--cudagraph-capture-sizes`, the list on the 1B NVFP4 embedder's model
  card): on the 1B BF16 embedder and the 1B NVFP4 reranker, speed stayed within 5%, loading took about 60 s
  longer and memory at rest rose by about 3.5 GB. They are not used there. On the 1B NVFP4 embedder, the
  `embed-1b-nvfp4` entry keeps them: up to 17% faster for small requests with several in flight, for about 50 s
  more load time and the same memory after load.

### Parser settings: repetition penalty, memory fraction and draft model

`docker/nemotron-parse/run.sh` runs the parser with the draft model from its own repository (DFlash2,
`dflash2/`, speculative decoding with 16 drafted tokens) at memory fraction 0.04, and requests use
repetition penalty 1.0. `NEMOTRON_PARSE_DRAFT_TOKENS` changes the draft length (`0` turns it off) and
`NEMOTRON_PARSE_GPU_MEMORY_UTILIZATION` the fraction. These are the measurements behind those choices.

Measured on vLLM 0.33.0, each row on a freshly started server, 3 repeats per cell, 45-line pages of
random words for throughput and the 12 labelled pages for quality. Cells are pages/s (p50 / p95 latency
in seconds); memory is at rest and after the throughput grid.

| Penalty | Memory fraction | Draft length | 1 in flight | 8 | 16 | 32 | GPU memory, GB | Words missed / added |
|--:|--:|--:|:--|:--|:--|:--|:--|:--|
| 1.1 | 0.03 | none | 0.52 (1.9 / 1.9) | 2.04 (3.9 / 5.1) | 2.45 (6.5 / 8.1) | 2.36 (12.3 / 20.9) | 2.8 / 3.4 | 1.8% / 0.4% |
| 1.1 (repeat) | 0.03 | none | 0.52 (1.9 / 2.0) | 2.04 (3.9 / 4.7) | 2.43 (6.5 / 8.7) | 2.45 (12.4 / 18.7) | 3.0 / 3.5 | 1.8% / 0.4% |
| 1.05 | 0.03 | none | 0.52 (1.9 / 2.0) | 2.04 (3.9 / 4.4) | 2.45 (6.5 / 8.5) | 2.56 (12.0 / 17.3) | 3.0 / 3.6 | 0.4% / 1.1% |
| 1.0 | 0.03 | none | 0.52 (1.9 / 2.0) | 2.05 (3.9 / 5.0) | 2.45 (6.4 / 8.9) | 2.34 (12.5 / 20.6) | 2.8 / 3.4 | 0.4% / 0.4% |
| 1.0 | 0.04 | none | 0.52 (1.9 / 1.9) | 2.06 (3.9 / 4.1) | 2.46 (6.4 / 8.8) | 2.65 (11.9 / 16.8) | 4.1 / 4.7 | 0.4% / 0.4% |
| 1.0 | 0.05 | none | 0.52 (1.9 / 1.9) | 2.05 (3.9 / 4.1) | 2.47 (6.4 / 7.3) | 2.65 (11.9 / 17.1) | 5.3 / 5.9 | 0.4% / 0.4% |
| 1.0 | 0.04 | 16 | 1.89 (0.5 / 0.6) | 3.70 (2.1 / 2.2) | 3.92 (4.0 / 5.9) | 3.72 (7.7 / 13.9) | 3.4 / 4.1 | 0.4% / 0.4% |
| 1.0 | 0.04 | 24 | 1.91 (0.5 / 0.5) | 3.68 (2.2 / 2.8) | 3.77 (4.2 / 6.8) | 3.60 (7.9 / 14.1) | 3.4 / 4.0 | 0.4% / 0.4% |
| 1.0 | 0.04 | 32 | 2.03 (0.5 / 0.5) | 3.66 (2.2 / 2.2) | 3.75 (4.2 / 5.9) | 3.81 (8.1 / 13.0) | 3.9 / 5.8 | 0.4% / 0.4% |

- **Draft model:** on the labelled pages it produced the same text as the run without it (similarity 1.0
  on every page, also at penalty 1.1), with no truncated pages; the penalty 1.0 comparison is
  `bench/results/parse-v033-draft0-f0.04.json`. It drafts from text only (vLLM logs that it does not use the
  image embeddings). Its speed-up was measured on random-word pages and may differ on
  other documents. It does not start at memory fraction 0.03: vLLM reports 0.06 GiB of KV cache where
  0.41 GiB is needed.
- **Repetition penalty:** 1.1, the model card's value, dropped two lines on one
  two-column page where the other column repeats them almost word for word. 1.05 kept them but wrote one
  line twice; 1.0 reproduced the page exactly. No page was truncated at any value. The card recommends a
  penalty to stop looping, which these pages may not provoke.
- **Memory fraction:** it only changes throughput at 32 in flight, where 0.04 beats 0.03 and 0.05 adds
  nothing.
- **Restarts:** the same settings on a new server gave the same text and scores. Speed repeated within 1%
  up to 16 in flight; at 32 it moved by about 4%, along with the KV cache size vLLM picked at startup.
- **vLLM 0.34.0:** at memory fraction 0.04 the parser does not start on it (0.05 GiB of KV cache where
  0.41 GiB is needed). At 0.05 it gave the same text on every page, speed within 2% and 3.2 / 3.9 GB of
  GPU memory. The script stays on 0.33.0.

Raw results: [`bench/results/`](../bench/results/) and `bench/results/aux_results.csv`.

## gpt-oss-120b, running alone (December 2026)

Setup: one DGX Spark, vLLM 0.32.0, memory fraction 0.7 (the current default is smaller, see
`config/models.yaml`), context 32,768, default attention backend, no other model server running. See
[Larger chat models](large-chat-model.md).

| Measure | Value |
|:--|:--|
| Cold load until ready (files evicted from the page cache) | 537 s |
| Restart until ready | 470 s |
| GPU memory | 85,580 MiB at start, 87,706 MiB under load |
| KV cache | 15.3 GiB, 394K tokens |
| Host memory still available | about 28 GiB (lowest sample 24.7 GiB) |
| Swap in use after loading | about 6 GiB, flat while serving |
| Generation rate, one request (server log) | 34.8 tokens/s |

Speed with synthetic log prompts of the given length, every prompt different, 512 output tokens per
request (reasoning included), temperature 0 and the default reasoning effort. Rates are medians of 3 repeats; no
request failed.

| Prompt tokens | In flight | Output tokens/s, all requests | Prompt tokens/s | Latency p50 / p95 |
|--:|--:|--:|--:|--:|
| 960 | 1 | 34 | 64 | 15.0 / 15.0 s |
| 960 | 8 | 116 | 218 | 35 / 36 s |
| 960 | 24 | 191 | 360 | 64 / 68 s |
| 7,840 | 1 | 29 | 453 | 17.4 / 17.4 s |
| 7,840 | 8 | 76 | 1,187 | 53 / 65 s |
| 7,840 | 24 | 105 | 1,635 | 111 / 154 s |

- The rates divide tokens by the whole wall time of a batch, so the output and prompt columns are not
  separate decode and prefill speeds.
- At 7,840 tokens and 24 in flight the three repeats ran one at a time, each with its own prompts; the
  latencies are the median of the three runs' percentiles.
- `--attention-backend TRITON_ATTN` generated at the same rate for one request (34.8-34.9 tokens/s) and
  used more GPU memory (89,012 MiB at start), so its entry does not set it.
- The load times assume the weights are already downloaded.

Raw results: `bench/results/gpt-oss-120b-*.json`.

## Gemma 4 26B-A4B, running alone (December 2026)

Setup as for gpt-oss above, with `gemma-4-26b` (`nvidia/Gemma-4-26B-A4B-NVFP4`): vLLM 0.32.0,
memory fraction 0.7, context 32,768, thinking off (the model's default).

| Measure | Value |
|:--|:--|
| Start until ready (weights already downloaded, page cache not cleared) | 253 s |
| GPU memory | 83,693 MiB at start, 84,223 MiB under load |
| KV cache | 62.1 GiB, 2.29M tokens (70 requests of 32,768) |
| Host memory still available | about 25 GiB (lowest sample 24.1 GiB) |

Speed with the same kind of synthetic prompts, 512 output tokens per request, temperature 0, medians of 3
repeats; no request failed. Prompt sizes differ a little from the gpt-oss table because the models
tokenize differently.

| Prompt tokens | In flight | Output tokens/s, all requests | Prompt tokens/s | Latency p50 / p95 |
|--:|--:|--:|--:|--:|
| 900 | 1 | 29 | 51 | 17.7 / 17.7 s |
| 900 | 8 | 170 | 299 | 24 / 24 s |
| 900 | 24 | 346 | 608 | 35 / 37 s |
| 7,920 | 1 | 26 | 409 | 19.3 / 19.4 s |
| 7,920 | 8 | 116 | 1,791 | 35 / 43 s |
| 7,920 | 24 | 179 | 2,777 | 67 / 95 s |

- For one request, gpt-oss is faster (34 and 29 output tokens/s); from 8 in flight Gemma is.
- These runs compare equal output lengths. A real reply with thinking off is much shorter than one with
  reasoning: a schema verdict took about 30 output tokens without thinking and about 250 with it.

Raw results: `bench/results/gemma-4-26b-*.json`.

## Two chat models side by side (December 2026)

`qwen3.5-9b` (GPU memory 35 GiB) and `gemma-4-26b` (30 GiB), started with one
`up qwen3.5-9b gemma-4-26b`: vLLM 0.32.0, context 32,768, thinking off.

| Measure | `qwen3.5-9b` | `gemma-4-26b` |
|:--|--:|--:|
| Start until ready, one after the other | 198 s | 190 s |
| GPU memory under load (planned) | 31.8 GiB (35) | 26.2 GiB (30) |
| Host memory (planned) | 5.5 GiB (5) | 6.5 GiB (8) |
| KV cache, tokens | 370,000 | 232,000 |
| Output tokens/s, only this server busy | 161 | 270 |
| Output tokens/s, both busy | 78 | 118 |

- Each busy server had 16 requests in flight, with synthetic prompts of about 800 to 1,400 tokens and 256
  output tokens each (`ignore_eos`), temperature 0. Throughput is from the server's `/metrics` over 60 s
  after a 20 s warm-up, one run each.
- With both busy, each produced a little under half of what it did alone: they share one GPU.
- With 64 requests in flight on each, some close to the context limit, no request failed and memory did not
  grow. The system still had about 45 GiB available, and swap use did not change.

## Two chat models at smaller sizes (January 2027)

The same two models, `qwen3.5-9b` started with `--memory 33` and `gemma-4-26b` at its catalogue size of 28 GiB:
vLLM 0.32.0, context 32,768, thinking off, each on its Unix socket.

| Measure | `qwen3.5-9b` | `gemma-4-26b` |
|:--|--:|--:|
| Start until ready, one after the other | 192 s | 172 s |
| KV cache, tokens | 307,000 | 215,000 |
| Requests of 32,768 tokens at once | 9 | 6 |
| GPU memory after the load (planned) | 29.6 GiB (33) | 25.7 GiB (28) |
| Host memory after the load (planned) | 5.4 GiB (6.5) | 6.5 GiB (7) |
| GPU + host, highest sample under load (planned) | 35.0 GiB (39.5) | 32.2 GiB (35) |

- Both servers were loaded at once with 16 requests in flight on each and synthetic prompts: 48 requests of
  about 900 to 960 tokens with 256 output tokens, then 16 of about 24,000 to 25,000 tokens with 512, which is
  more than either KV cache holds at once. No request failed.
- The system kept at least 47 GiB available, and swap use did not change.

## Qwen3.8-27B, running alone (December 2026)

`qwen3.8-27b` at memory fraction 0.7, context 32,768, thinking off unless noted.

- Start: ready in 592 s including a 205 s download. GPU memory 83,400 to 83,900 MiB.
- One request at a time: 11.9 output tokens/s. Three tool calls in one request and 3 of 3 JSON-schema requests
  passed.
- JSON output with 1, 8 and 24 requests in flight: every reply was valid with the expected verdict, with
  thinking off and on. Repeating 12 items three times gave the same verdict each time. 184 replies had no
  garbled output.
- The thinking-switch check **failed**. Reasoning appeared only when turned on, as expected, but replies with
  thinking off were longer on average (96 tokens against 66), because some wrote the working into the answer.
  With thinking off 3 of 4 questions were right (one sum was answered "12" instead of 60); with it on, 4 of 4.

Raw results: [`bench/results/qwen3.8-27b-checks.json`](../bench/results/qwen3.8-27b-checks.json).
