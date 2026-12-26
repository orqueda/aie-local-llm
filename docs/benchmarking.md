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

```bash
# 1. Optional: drop the model's files from the page cache so the load is a true cold start.
uv run python bench/serve_bench.py evict ~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8

# 2. Start an engine and time it until /v1/models answers.
t0=$(date +%s.%N)
VLLM_MODEL=Qwen/Qwen3.8-27B-FP8 VLLM_MAX_MODEL_LEN=262144 VLLM_GPU_MEMORY_UTILIZATION=0.35 \
VLLM_EXTRA_ARGS="--kv-cache-dtype fp8 --reasoning-parser qwen3 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --language-model-only" \
  bash docker/vllm/run.sh
uv run python bench/serve_bench.py wait --base-url http://127.0.0.1:8000/v1 --started-at "$t0"

# 3. Run the suite. Results go to bench/results/<label>.json and a row in bench/results/results.csv.
uv run python bench/serve_bench.py run --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3.8-27B-FP8 --label vllm-fp8 --container aie-local-llm-vllm \
  --prefill-lengths 8192,32768,131072,250000

bash docker/stop.sh
```

To reproduce the MTP result below, add `VLLM_MTP_TOKENS=3` and lower `--max-num-seqs` (via
`VLLM_EXTRA_ARGS`) and `VLLM_MAX_MODEL_LEN`, since MTP's linear-attention state cache needs more
headroom per sequence than the default `--max-num-seqs` leaves at this memory fraction:

```bash
VLLM_MODEL=nvidia/Qwen3.8-27B-NVFP4 VLLM_MAX_MODEL_LEN=196608 VLLM_GPU_MEMORY_UTILIZATION=0.35 \
VLLM_MTP_TOKENS=3 \
VLLM_EXTRA_ARGS="--kv-cache-dtype fp8 --reasoning-parser qwen3 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --language-model-only --max-num-seqs 8" \
  bash docker/vllm/run.sh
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
  `docker/vllm-lmcache/run.sh` uses it directly. With Qwen3.8 (hybrid attention), the LMCache connector
  fails at startup with `Failed to promote local KV cache specs to one unified type`, also with
  `--disable-hybrid-kv-cache-manager`. vLLM's built-in prefix caching still works for this model.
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
# Embedder (Tutorial 2), running on 127.0.0.1:8010
uv run python bench/aux_bench.py embed \
  --base-url http://127.0.0.1:8010/v1 --model nvidia/Nemotron-3.5-Embed-8B-BF16 \
  --label embed-8b-bf16 --container aie-local-llm-nemotron-embed

# Reranker (Tutorial 3), on 127.0.0.1:8011. Batched pairs are rendered with the chat template that
# docker/nemotron-rerank/run.sh generates (--chat-template to point elsewhere).
uv run python bench/aux_bench.py rerank \
  --base-url http://127.0.0.1:8011/v1 --model nvidia/Nemotron-3.5-Rerank-8B-BF16 \
  --label rerank-8b-bf16 --container aie-local-llm-nemotron-rerank

# Parser (Tutorial 4), on 127.0.0.1:8012. --parse-image renders the synthetic pages with that image's
# Pillow, in a short-lived container without network access.
uv run python bench/aux_bench.py parse \
  --base-url http://127.0.0.1:8012/v1 --model nvidia/Nemotron-3.5-Parse \
  --label parse --container aie-local-llm-nemotron-parse \
  --parse-image vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e
```

The full `embed` grid with 3 repeats can take more than 10 minutes. To shorten a run, split it with
`--batch-sizes 1,16` and `--batch-sizes 64,128`, with a different `--label` for each.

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

Setup: one DGX Spark (GB10), BF16 8B embedder and reranker (vLLM 0.32.0, memory fraction 0.3) and the
parser (vLLM 0.33.0), synthetic data, 3 repeats per cell, one service under load at a time (any others
already running were idle; no chat LLM). The `parse` rows below were measured at memory fraction 0.03,
penalty 1.1 and without the draft model, the defaults at the time; see "Parser settings" for the current
ones.

| Service | Setting | Throughput | Latency p50 / p95 |
|:--|:--|:--|:--|
| `embed` | batch 1, 1 in flight | 10.0 passages/s | 0.10 / 0.10 s |
| `embed` | batch 16, 1 in flight | 19.9 passages/s | 0.81 / 0.84 s |
| `embed` | batch 16, 4 in flight | 23.0 passages/s (~5,040 tok/s) | 2.8 / 2.8 s |
| `embed` | best: batch 16, 16 in flight | 23.6 passages/s (~5,170 tok/s) | 6.7 / 10.9 s |
| `rerank` | 1 pair per request, 1 in flight | 8.8 pairs/s | 0.11 / 0.12 s |
| `rerank` | 1 pair per request, 32 in flight | 20.4 pairs/s (~4,740 tok/s) | 1.55 / 1.66 s |
| `rerank` | 8 pairs per request, 4 in flight | 20.8 pairs/s | 1.53 / 1.57 s |
| `parse` | 1 in flight | 0.53 pages/s | 1.9 / 1.9 s |
| `parse` | 8 in flight | 1.95 pages/s | 4.1 / 4.3 s |
| `parse` | 16 in flight | 2.45 pages/s (~1,490 output tok/s) | 6.5 / 9.1 s |
| `parse` | 32 in flight | 2.32 pages/s | 12.6 / 20.9 s |

| Service | Load time | GPU memory at rest | Highest seen after load |
|:--|--:|--:|--:|
| `embed` | 94 s | 17.1 GB | 25.0 GB |
| `rerank` | 116 s | 17.1 GB | 28.8 GB |
| `parse` | 123 s | 2.8 GB | 3.4 GB |

(GB here is MiB / 1,000, as in the tutorials.)

Observations:

- `embed` and `rerank` are compute-bound: larger batches or more requests in flight stop helping at
  about 23 passages/s and 21 pairs/s, while latency keeps rising.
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
  on every page, also at penalty 1.1), with no truncated pages. It drafts from text only (vLLM logs that it
  does not use the image embeddings). Its speed-up was measured on random-word pages and may differ on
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

Raw results: [`bench/results/`](../bench/results/) and `bench/results/aux_results.csv`.
