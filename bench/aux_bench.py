"""Benchmark the auxiliary hosted models: embedder, reranker, document parser.

Measures throughput across batch-size and concurrency grids for the three standalone services
in ``docker/nemotron-{embed,rerank,parse}/run.sh`` — ``/v1/embeddings``, ``/classify``, and
``/v1/chat/completions`` with an image — plus equivalence checks against a saved reference run,
so a faster checkpoint or profile can be validated before anyone adopts it.

All data is synthetic, generated from a fixed seed; nothing real is sent or stored.

Subcommands::

    aux_bench.py embed  --base-url URL --model NAME --label L
    aux_bench.py rerank --base-url URL --model NAME --label L
    aux_bench.py parse  --base-url URL --model NAME --label L --parse-image IMAGE

For readiness polling and page-cache eviction, reuse ``bench/serve_bench.py``'s ``wait``/``evict``
subcommands directly — the same ``/v1/models`` readiness check and page-cache helper apply here.

See ``docs/benchmarking.md`` for the full workflow.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import random
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from bench.serve_bench import DEFAULT_SEED, memory_snapshot

# --------------------------------------------------------------------------------------------
# Synthetic data
# --------------------------------------------------------------------------------------------

_AUX_WORDS = (
    "penguin volcano river policy employee benefit health plan coverage deductible network "
    "provider claim annual review manager budget quarter revenue forecast contract vendor "
    "security incident response backup database server latency throughput cluster storage "
    "retention archive customer invoice payment"
).split()

DEFAULT_RERANK_QUERY = "What is the deductible for the health plan?"


def synthetic_passages(n: int, words_per_passage: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return [" ".join(rng.choice(_AUX_WORDS) for _ in range(words_per_passage)) for _ in range(n)]


def ensure_image_present(image: str) -> None:
    # `docker images -q` can miss digest-pinned references that `docker image inspect`
    # (checking the image store directly) still finds, so use the latter.
    proc = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{image} is not pulled locally; run its docker/*/run.sh once (it pulls "
            f"automatically), or `docker pull {image}`."
        )


def synthetic_page_data_urls(n: int, image: str, seed: int, timeout_s: float = 180.0) -> list[str]:
    """Render ``n`` synthetic text pages as base64 PNG data URLs.

    Shells out to *image* (the pinned vLLM image already serving the parser) for its bundled
    Pillow, rather than adding Pillow as a project dependency just for this benchmark.
    """
    ensure_image_present(image)
    script = (
        "import base64,io,random\n"
        "from PIL import Image, ImageDraw\n"
        f"random.seed({seed})\n"
        f"words={_AUX_WORDS!r}\n"
        f"for _ in range({n}):\n"
        "    img=Image.new('RGB',(1100,1400),'white')\n"
        "    d=ImageDraw.Draw(img)\n"
        "    for i in range(45):\n"
        "        d.text((40,40+i*28),' '.join(random.choice(words) for _ in range(14)),"
        "fill='black')\n"
        "    buf=io.BytesIO(); img.save(buf,'PNG')\n"
        "    print(base64.b64encode(buf.getvalue()).decode())\n"
    )
    proc = subprocess.run(
        ["docker", "run", "--rm", "--entrypoint", "python3", image, "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"synthetic page generation failed: {proc.stderr[-2000:]}")
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    return [f"data:image/png;base64,{line}" for line in lines]


# --------------------------------------------------------------------------------------------
# Equivalence checks (pure functions, independent of any HTTP call)
# --------------------------------------------------------------------------------------------


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"vector length mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def topk_overlap(ref_order: list[int], cand_order: list[int], k: int) -> float:
    """Fraction of the reference's top-``k`` indices also in the candidate's top-``k``."""
    k = min(k, len(ref_order), len(cand_order))
    if k == 0:
        return 1.0
    return len(set(ref_order[:k]) & set(cand_order[:k])) / k


def spearman_correlation(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation between two equal-length score lists (ties get average rank)."""
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    n = len(a)
    if n < 2:
        return 1.0

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: values[i])
        result = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg_rank = (i + j) / 2 + 1
            for idx in range(i, j + 1):
                result[order[idx]] = avg_rank
            i = j + 1
        return result

    ra, rb = ranks(a), ranks(b)
    d2 = sum((x - y) ** 2 for x, y in zip(ra, rb, strict=True))
    return 1 - (6 * d2) / (n * (n**2 - 1))


def text_similarity(a: str, b: str) -> float:
    """Char-level similarity ratio (0-1) for comparing generative parse output."""
    return difflib.SequenceMatcher(None, a, b).ratio()


# --------------------------------------------------------------------------------------------
# Embed
# --------------------------------------------------------------------------------------------


@dataclass
class EmbedConfig:
    base_url: str
    model: str
    label: str
    seed: int = DEFAULT_SEED
    n_items: int = 256
    batch_sizes: list[int] = field(default_factory=lambda: [1, 16, 64, 128])
    worker_counts: list[int] = field(default_factory=lambda: [1, 4, 16])
    passage_words: int = 200
    timeout_s: float = 600.0


def root_url(base_url: str) -> str:
    """Strip a trailing ``/v1`` from *base_url*.

    ``/tokenize`` and ``/classify`` are vLLM-specific extension endpoints served at the root,
    not under ``/v1`` like the OpenAI-standard ``/embeddings`` and ``/chat/completions``.
    """
    return base_url[: -len("/v1")] if base_url.endswith("/v1") else base_url


def probe_token_count(client: httpx.Client, base_url: str, model: str, text: str) -> int:
    r = client.post(
        f"{root_url(base_url)}/tokenize", json={"model": model, "prompt": text}, timeout=30
    )
    r.raise_for_status()
    return int(r.json()["count"])


def embed_batch(
    client: httpx.Client, base_url: str, model: str, batch: list[str]
) -> list[list[float]]:
    r = client.post(f"{base_url}/embeddings", json={"model": model, "input": batch})
    r.raise_for_status()
    return [item["embedding"] for item in r.json()["data"]]


def measure_embed(cfg: EmbedConfig) -> dict[str, Any]:
    passages = synthetic_passages(cfg.n_items, cfg.passage_words, cfg.seed)
    client = httpx.Client(timeout=cfg.timeout_s)
    tokens_per_item = probe_token_count(client, cfg.base_url, cfg.model, passages[0])
    embed_batch(client, cfg.base_url, cfg.model, passages[:4])  # warm-up
    grid = []
    for batch_size in cfg.batch_sizes:
        for workers in cfg.worker_counts:
            n = max(cfg.n_items, batch_size * workers)
            items = [passages[i % len(passages)] for i in range(n)]
            batches = [items[i : i + batch_size] for i in range(0, n, batch_size)]
            print(
                f"[{cfg.label}] embed batch={batch_size} workers={workers} ...",
                file=sys.stderr,
                flush=True,
            )
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(lambda b: embed_batch(client, cfg.base_url, cfg.model, b), batches))
            elapsed = time.perf_counter() - start
            grid.append(
                {
                    "batch_size": batch_size,
                    "workers": workers,
                    "items_per_s": round(n / elapsed, 2),
                    "tokens_per_s": round(n * tokens_per_item / elapsed, 1),
                }
            )
    return {"tokens_per_item": tokens_per_item, "grid": grid}


def save_embed_reference(cfg: EmbedConfig, texts: list[str], path: Path) -> None:
    client = httpx.Client(timeout=cfg.timeout_s)
    vectors = embed_batch(client, cfg.base_url, cfg.model, texts)
    path.write_text(json.dumps({"model": cfg.model, "texts": texts, "embeddings": vectors}))


def compare_embed_reference(cfg: EmbedConfig, path: Path) -> dict[str, Any]:
    reference = json.loads(path.read_text())
    client = httpx.Client(timeout=cfg.timeout_s)
    candidate = embed_batch(client, cfg.base_url, cfg.model, reference["texts"])
    ref_vecs = reference["embeddings"]
    if len(ref_vecs[0]) != len(candidate[0]):
        return {
            "comparable": False,
            "reason": f"different dimensions: reference {len(ref_vecs[0])} vs "
            f"candidate {len(candidate[0])}",
        }
    similarities = [cosine_similarity(r, c) for r, c in zip(ref_vecs, candidate, strict=True)]
    return {
        "comparable": True,
        "reference_model": reference["model"],
        "mean_cosine_similarity": round(statistics.mean(similarities), 4),
        "min_cosine_similarity": round(min(similarities), 4),
    }


def run_embed(
    cfg: EmbedConfig,
    container: str | None,
    save_reference: Path | None,
    compare_reference: Path | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "service": "embed",
        "label": cfg.label,
        "model": cfg.model,
        "config": asdict(cfg),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "memory_before": memory_snapshot(container),
    }
    result.update(measure_embed(cfg))
    if save_reference:
        texts = synthetic_passages(32, cfg.passage_words, cfg.seed)
        save_embed_reference(cfg, texts, save_reference)
        result["saved_reference"] = str(save_reference)
    if compare_reference:
        result["equivalence"] = compare_embed_reference(cfg, compare_reference)
    result["memory_after"] = memory_snapshot(container)
    return result


# --------------------------------------------------------------------------------------------
# Rerank
# --------------------------------------------------------------------------------------------


@dataclass
class RerankConfig:
    base_url: str
    model: str
    label: str
    seed: int = DEFAULT_SEED
    n_items: int = 256
    concurrencies: list[int] = field(default_factory=lambda: [1, 8, 32])
    passage_words: int = 200
    query: str = DEFAULT_RERANK_QUERY
    timeout_s: float = 600.0


def classify_pair(
    client: httpx.Client, base_url: str, model: str, query: str, document: str
) -> float:
    body = {
        "model": model,
        "messages": [
            {"role": "query", "content": [{"type": "text", "text": query}]},
            {"role": "document", "content": [{"type": "text", "text": document}]},
        ],
        "add_special_tokens": False,
        "use_activation": False,
    }
    r = client.post(f"{root_url(base_url)}/classify", json=body)
    r.raise_for_status()
    return float(r.json()["data"][0]["probs"][0])


def classify_batch_input(
    client: httpx.Client, base_url: str, model: str, texts: list[str]
) -> list[float]:
    """Pre-templated pairs sharing one request, via ``/classify``'s plain ``input`` list."""
    r = client.post(f"{root_url(base_url)}/classify", json={"model": model, "input": texts})
    r.raise_for_status()
    return [float(row["probs"][0]) for row in r.json()["data"]]


def measure_rerank(cfg: RerankConfig) -> dict[str, Any]:
    documents = synthetic_passages(cfg.n_items, cfg.passage_words, cfg.seed)
    client = httpx.Client(timeout=cfg.timeout_s)
    tokens_per_item = probe_token_count(client, cfg.base_url, cfg.model, documents[0])
    classify_pair(client, cfg.base_url, cfg.model, cfg.query, documents[0])  # warm-up
    grid = []
    for workers in cfg.concurrencies:
        n = max(cfg.n_items, workers * 8)
        docs = [documents[i % len(documents)] for i in range(n)]
        print(f"[{cfg.label}] rerank workers={workers} ...", file=sys.stderr, flush=True)
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(
                pool.map(
                    lambda d: classify_pair(client, cfg.base_url, cfg.model, cfg.query, d), docs
                )
            )
        elapsed = time.perf_counter() - start
        grid.append(
            {
                "workers": workers,
                "pairs_per_s": round(n / elapsed, 2),
                "tokens_per_s": round(n * tokens_per_item / elapsed, 1),
            }
        )
    batched: dict[str, Any] = {}
    try:
        pre_templated = [f"{cfg.query} [SEP] {d}" for d in documents[:32]]
        start = time.perf_counter()
        classify_batch_input(client, cfg.base_url, cfg.model, pre_templated)
        elapsed = time.perf_counter() - start
        batched = {"n": len(pre_templated), "pairs_per_s": round(len(pre_templated) / elapsed, 2)}
    except httpx.HTTPStatusError as exc:
        batched = {"error": f"server rejected a plain 'input' list: {exc}"[:300]}
    return {"tokens_per_item": tokens_per_item, "grid": grid, "batched_input": batched}


def save_rerank_reference(cfg: RerankConfig, documents: list[str], path: Path) -> None:
    client = httpx.Client(timeout=cfg.timeout_s)
    scores = [classify_pair(client, cfg.base_url, cfg.model, cfg.query, d) for d in documents]
    path.write_text(
        json.dumps(
            {"model": cfg.model, "query": cfg.query, "documents": documents, "scores": scores}
        )
    )


def compare_rerank_reference(cfg: RerankConfig, path: Path, top_k: int = 10) -> dict[str, Any]:
    reference = json.loads(path.read_text())
    client = httpx.Client(timeout=cfg.timeout_s)
    candidate_scores = [
        classify_pair(client, cfg.base_url, cfg.model, reference["query"], d)
        for d in reference["documents"]
    ]
    ref_scores = reference["scores"]
    ref_order = sorted(range(len(ref_scores)), key=lambda i: ref_scores[i], reverse=True)
    cand_order = sorted(
        range(len(candidate_scores)), key=lambda i: candidate_scores[i], reverse=True
    )
    return {
        "reference_model": reference["model"],
        "spearman": round(spearman_correlation(ref_scores, candidate_scores), 4),
        "topk_overlap": round(topk_overlap(ref_order, cand_order, top_k), 4),
    }


def run_rerank(
    cfg: RerankConfig,
    container: str | None,
    save_reference: Path | None,
    compare_reference: Path | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "service": "rerank",
        "label": cfg.label,
        "model": cfg.model,
        "config": asdict(cfg),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "memory_before": memory_snapshot(container),
    }
    result.update(measure_rerank(cfg))
    if save_reference:
        documents = synthetic_passages(32, cfg.passage_words, cfg.seed)
        save_rerank_reference(cfg, documents, save_reference)
        result["saved_reference"] = str(save_reference)
    if compare_reference:
        result["equivalence"] = compare_rerank_reference(cfg, compare_reference)
    result["memory_after"] = memory_snapshot(container)
    return result


# --------------------------------------------------------------------------------------------
# Parse
# --------------------------------------------------------------------------------------------


@dataclass
class ParseConfig:
    base_url: str
    model: str
    label: str
    parse_image: str
    seed: int = DEFAULT_SEED
    n_pages: int = 16
    concurrencies: list[int] = field(default_factory=lambda: [1, 4, 8])
    max_tokens: int = 1024
    timeout_s: float = 600.0


def parse_page(
    client: httpx.Client, base_url: str, model: str, data_url: str, max_tokens: int
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "Parse this document to markdown."},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    r = client.post(f"{base_url}/chat/completions", json=body)
    r.raise_for_status()
    data = r.json()
    return {
        "content": data["choices"][0]["message"]["content"],
        "prompt_tokens": data["usage"]["prompt_tokens"],
        "completion_tokens": data["usage"]["completion_tokens"],
    }


def measure_parse(cfg: ParseConfig) -> dict[str, Any]:
    pages = synthetic_page_data_urls(cfg.n_pages, cfg.parse_image, cfg.seed)
    client = httpx.Client(timeout=cfg.timeout_s)
    parse_page(client, cfg.base_url, cfg.model, pages[0], cfg.max_tokens)  # warm-up
    grid = []
    for workers in cfg.concurrencies:
        n = max(cfg.n_pages, workers * 2)
        batch = [pages[i % len(pages)] for i in range(n)]
        print(f"[{cfg.label}] parse workers={workers} ...", file=sys.stderr, flush=True)
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(
                pool.map(
                    lambda p: parse_page(client, cfg.base_url, cfg.model, p, cfg.max_tokens),
                    batch,
                )
            )
        elapsed = time.perf_counter() - start
        prompt_tok = sum(r["prompt_tokens"] for r in results)
        completion_tok = sum(r["completion_tokens"] for r in results)
        grid.append(
            {
                "workers": workers,
                "pages_per_s": round(n / elapsed, 2),
                "prompt_tokens_per_s": round(prompt_tok / elapsed, 1),
                "completion_tokens_per_s": round(completion_tok / elapsed, 1),
                "avg_prompt_tokens": round(prompt_tok / n, 1),
                "avg_completion_tokens": round(completion_tok / n, 1),
            }
        )
    return {"grid": grid}


def save_parse_reference(cfg: ParseConfig, pages: list[str], path: Path) -> None:
    client = httpx.Client(timeout=cfg.timeout_s)
    outputs = [
        parse_page(client, cfg.base_url, cfg.model, p, cfg.max_tokens)["content"] for p in pages
    ]
    path.write_text(json.dumps({"model": cfg.model, "pages": pages, "outputs": outputs}))


def compare_parse_reference(cfg: ParseConfig, path: Path) -> dict[str, Any]:
    reference = json.loads(path.read_text())
    client = httpx.Client(timeout=cfg.timeout_s)
    candidate_outputs = [
        parse_page(client, cfg.base_url, cfg.model, p, cfg.max_tokens)["content"]
        for p in reference["pages"]
    ]
    sims = [
        text_similarity(r, c) for r, c in zip(reference["outputs"], candidate_outputs, strict=True)
    ]
    return {
        "reference_model": reference["model"],
        "mean_text_similarity": round(statistics.mean(sims), 4),
        "min_text_similarity": round(min(sims), 4),
    }


def run_parse(
    cfg: ParseConfig,
    container: str | None,
    save_reference: Path | None,
    compare_reference: Path | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "service": "parse",
        "label": cfg.label,
        "model": cfg.model,
        "config": asdict(cfg),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "memory_before": memory_snapshot(container),
    }
    result.update(measure_parse(cfg))
    if save_reference:
        pages = synthetic_page_data_urls(8, cfg.parse_image, cfg.seed)
        save_parse_reference(cfg, pages, save_reference)
        result["saved_reference"] = str(save_reference)
    if compare_reference:
        result["equivalence"] = compare_parse_reference(cfg, compare_reference)
    result["memory_after"] = memory_snapshot(container)
    return result


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------

AUX_CSV_FIELDS = [
    "label",
    "service",
    "started_at",
    "model",
    "best_items_per_s",
    "best_tokens_per_s",
    "equivalence",
    "host_used_mib",
    "host_available_mib",
    "psi_some_avg10",
]

_RATE_KEY = {"embed": "items_per_s", "rerank": "pairs_per_s", "parse": "pages_per_s"}
_TOKEN_RATE_KEY = {
    "embed": "tokens_per_s",
    "rerank": "tokens_per_s",
    "parse": "completion_tokens_per_s",
}


def _best_rate(grid: list[dict[str, Any]], rate_key: str) -> float | None:
    values = [row[rate_key] for row in grid if rate_key in row]
    return max(values) if values else None


def aux_csv_row(result: dict[str, Any]) -> dict[str, Any]:
    grid = result.get("grid", [])
    service = result["service"]
    equivalence = result.get("equivalence")
    mem = result.get("memory_before", {})
    return {
        "label": result["label"],
        "service": service,
        "started_at": result["started_at"],
        "model": result["model"],
        "best_items_per_s": _best_rate(grid, _RATE_KEY[service]) or "",
        "best_tokens_per_s": _best_rate(grid, _TOKEN_RATE_KEY[service]) or "",
        "equivalence": json.dumps(equivalence) if equivalence else "",
        "host_used_mib": mem.get("host_used_mib", ""),
        "host_available_mib": mem.get("host_available_mib", ""),
        "psi_some_avg10": mem.get("psi_memory", {}).get("some_avg10", ""),
    }


def write_aux_results(result: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['label']}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    csv_path = out_dir / "aux_results.csv"
    new = not csv_path.exists()
    with csv_path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=AUX_CSV_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(aux_csv_row(result))
    return path


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def _parse_int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else "")
    sub = parser.add_subparsers(dest="command", required=True)

    embed = sub.add_parser("embed", help="benchmark the embedding service")
    embed.add_argument("--base-url", required=True)
    embed.add_argument("--model", required=True, help="served model name")
    embed.add_argument("--label", required=True, help="result name, e.g. embed-bf16-8b")
    embed.add_argument("--seed", type=int, default=DEFAULT_SEED)
    embed.add_argument("--n-items", type=int, default=256)
    embed.add_argument("--batch-sizes", type=_parse_int_list, default=[1, 16, 64, 128])
    embed.add_argument("--workers", type=_parse_int_list, default=[1, 4, 16])
    embed.add_argument("--passage-words", type=int, default=200)
    embed.add_argument("--container", default=None, help="container name for memory snapshot")
    embed.add_argument("--save-reference", type=Path, default=None)
    embed.add_argument("--compare-reference", type=Path, default=None)
    embed.add_argument("--out", type=Path, default=Path("bench/results"))

    rerank = sub.add_parser("rerank", help="benchmark the reranking service")
    rerank.add_argument("--base-url", required=True)
    rerank.add_argument("--model", required=True, help="served model name")
    rerank.add_argument("--label", required=True, help="result name, e.g. rerank-bf16-8b")
    rerank.add_argument("--seed", type=int, default=DEFAULT_SEED)
    rerank.add_argument("--n-items", type=int, default=256)
    rerank.add_argument("--concurrencies", type=_parse_int_list, default=[1, 8, 32])
    rerank.add_argument("--passage-words", type=int, default=200)
    rerank.add_argument("--query", default=DEFAULT_RERANK_QUERY)
    rerank.add_argument("--container", default=None, help="container name for memory snapshot")
    rerank.add_argument("--save-reference", type=Path, default=None)
    rerank.add_argument("--compare-reference", type=Path, default=None)
    rerank.add_argument("--out", type=Path, default=Path("bench/results"))

    parse = sub.add_parser("parse", help="benchmark the document-parsing service")
    parse.add_argument("--base-url", required=True)
    parse.add_argument("--model", required=True, help="served model name")
    parse.add_argument("--label", required=True, help="result name, e.g. parse-baseline")
    parse.add_argument(
        "--parse-image",
        required=True,
        help="pinned vLLM image used to render synthetic test pages (needs its bundled Pillow)",
    )
    parse.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parse.add_argument("--n-pages", type=int, default=16)
    parse.add_argument("--concurrencies", type=_parse_int_list, default=[1, 4, 8])
    parse.add_argument("--max-tokens", type=int, default=1024)
    parse.add_argument("--container", default=None, help="container name for memory snapshot")
    parse.add_argument("--save-reference", type=Path, default=None)
    parse.add_argument("--compare-reference", type=Path, default=None)
    parse.add_argument("--out", type=Path, default=Path("bench/results"))

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "embed":
        embed_cfg = EmbedConfig(
            base_url=args.base_url,
            model=args.model,
            label=args.label,
            seed=args.seed,
            n_items=args.n_items,
            batch_sizes=args.batch_sizes,
            worker_counts=args.workers,
            passage_words=args.passage_words,
        )
        result = run_embed(embed_cfg, args.container, args.save_reference, args.compare_reference)
    elif args.command == "rerank":
        rerank_cfg = RerankConfig(
            base_url=args.base_url,
            model=args.model,
            label=args.label,
            seed=args.seed,
            n_items=args.n_items,
            concurrencies=args.concurrencies,
            passage_words=args.passage_words,
            query=args.query,
        )
        result = run_rerank(rerank_cfg, args.container, args.save_reference, args.compare_reference)
    else:
        parse_cfg = ParseConfig(
            base_url=args.base_url,
            model=args.model,
            label=args.label,
            parse_image=args.parse_image,
            seed=args.seed,
            n_pages=args.n_pages,
            concurrencies=args.concurrencies,
            max_tokens=args.max_tokens,
        )
        result = run_parse(parse_cfg, args.container, args.save_reference, args.compare_reference)
    path = write_aux_results(result, args.out)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
