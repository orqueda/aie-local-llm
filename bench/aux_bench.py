"""Benchmark the auxiliary hosted models: embedder, reranker, document parser.

For each service (``docker/nemotron-{embed,rerank,parse}/run.sh``) this measures throughput and
p50/p95 latency across batch-size and concurrency grids, scores a small labelled synthetic set,
and can compare that against a saved reference run. It records what was measured (image digest,
vLLM version, model revision, server flags, load time, GPU memory). It applies no thresholds.

All data is synthetic; nothing real is sent or stored.

Subcommands::

    aux_bench.py embed  --base-url URL --model NAME --label L --container C
    aux_bench.py rerank --base-url URL --model NAME --label L --container C
    aux_bench.py parse  --base-url URL --model NAME --label L --container C --parse-image IMAGE

For readiness polling and page-cache eviction, use ``bench/serve_bench.py wait`` / ``evict``.
See ``docs/benchmarking.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from bench import aux_formats as fmt
from bench import aux_identity as identity
from bench import aux_quality as quality
from bench.serve_bench import DEFAULT_SEED, memory_snapshot

# Where the launcher (app/aux_models) writes the template it starts the server with.
CHAT_TEMPLATE_DIR = Path("docker/nemotron-rerank/.generated")
DEFAULT_RERANK_QUERY = "What is the deductible for the health plan?"

# --------------------------------------------------------------------------------------------
# Synthetic data for throughput
# --------------------------------------------------------------------------------------------

_AUX_WORDS = (
    "penguin volcano river policy employee benefit health plan coverage deductible network "
    "provider claim annual review manager budget quarter revenue forecast contract vendor "
    "security incident response backup database server latency throughput cluster storage "
    "retention archive customer invoice payment"
).split()


def synthetic_passages(n: int, words_per_passage: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return [" ".join(rng.choice(_AUX_WORDS) for _ in range(words_per_passage)) for _ in range(n)]


# --------------------------------------------------------------------------------------------
# Page rendering
# --------------------------------------------------------------------------------------------

PageOps = list[list[Any]]  # ["text", x, y, size, string] or ["line", x1, y1, x2, y2]


def layout_page(page: dict[str, Any]) -> tuple[PageOps, str]:
    """Drawing operations for a page description, and its text in reading order."""
    ops: PageOps = []
    words: list[str] = []
    y = 50

    def text(x: int, at: int, value: str, size: int) -> None:
        ops.append(["text", x, at, size, value])
        words.append(value)

    for block in page["blocks"]:
        size = block.get("size", 24)
        line = size * 3 // 2
        if block["type"] == "heading":
            text(60, y, block["text"], block.get("size", 40))
            y += block.get("size", 40) * 2
        elif block["type"] == "text":
            for value in block["lines"]:
                text(60, y, value, size)
                y += line
        elif block["type"] == "table":
            rows = block["rows"]
            width, height = 980 // len(rows[0]), size * 2
            right = 60 + width * len(rows[0])
            for r, row in enumerate(rows):
                ops.append(["line", 60, y + r * height, right, y + r * height])
                for c, cell in enumerate(row):
                    text(70 + c * width, y + r * height + size * 2 // 5, cell, size)
            bottom = y + len(rows) * height
            ops.append(["line", 60, bottom, right, bottom])
            ops.extend(
                ["line", 60 + c * width, y, 60 + c * width, bottom] for c in range(len(rows[0]) + 1)
            )
            y = bottom + 30
        elif block["type"] == "columns":
            # Each column is read to its end before the next one.
            columns = block["columns"]
            for n, column in enumerate(columns):
                for i, value in enumerate(column):
                    text(60 + n * (1000 // len(columns)), y + i * line, value, size)
            y += line * max(len(column) for column in columns)
        else:
            raise ValueError(f"unknown block type: {block['type']}")
        y += 20
    return ops, "\n".join(words)


def dense_pages(n: int, seed: int) -> list[PageOps]:
    """``n`` different full pages of random words, so no page is sent twice in a run."""
    rng = random.Random(seed)
    return [
        [["text", 40, 30, 24, f"Page {page} of set {seed}"]]
        + [
            ["text", 40, 80 + i * 29, 18, " ".join(rng.choice(_AUX_WORDS) for _ in range(12))]
            for i in range(45)
        ]
        for page in range(n)
    ]


_RENDER_SCRIPT = """
import base64, io, json, sys
from PIL import Image, ImageDraw, ImageFilter, ImageFont
for page in json.load(sys.stdin):
    fx = page['effects']
    paper, ink = (fx.get('paper', 255),) * 3, (fx.get('ink', 0),) * 3
    img = Image.new('RGB', (1100, 1400), paper)
    draw = ImageDraw.Draw(img)
    for op in page['ops']:
        if op[0] == 'text':
            draw.text((op[1], op[2]), op[4], fill=ink, font=ImageFont.load_default(size=op[3]))
        else:
            draw.line(op[1:], fill=ink, width=2)
    if 'rotate' in fx:
        img = img.rotate(fx['rotate'], resample=Image.BICUBIC, fillcolor=paper)
    if 'blur' in fx:
        img = img.filter(ImageFilter.GaussianBlur(fx['blur']))
    if 'scale' in fx:
        img = img.resize((round(1100 * fx['scale']), round(1400 * fx['scale'])), Image.LANCZOS)
    buf = io.BytesIO()
    if 'jpeg' in fx:
        kind = 'jpeg'
        img.convert('L').save(buf, 'JPEG', quality=fx['jpeg'])
    else:
        kind = 'png'
        img.save(buf, 'PNG')
    print('data:image/%s;base64,%s' % (kind, base64.b64encode(buf.getvalue()).decode()))
"""


def ensure_image_present(image: str) -> None:
    # `docker images -q` can miss digest-pinned references that `docker image inspect` finds.
    proc = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{image} is not pulled locally; run its docker/*/run.sh once (it pulls "
            f"automatically), or `docker pull {image}`."
        )


def render_pages(
    pages: list[PageOps],
    image: str,
    effects: list[dict[str, float]] | None = None,
    timeout_s: float = 600.0,
) -> list[str]:
    """Image data URLs, drawn by *image*'s own Pillow in a short-lived container."""
    ensure_image_present(image)
    specs = [
        {"ops": ops, "effects": fx}
        for ops, fx in zip(pages, effects or [{} for _ in pages], strict=True)
    ]
    cmd = ["docker", "run", "--rm", "-i", "--network", "none", "--entrypoint", "python3"]
    proc = subprocess.run(
        [*cmd, image, "-c", _RENDER_SCRIPT],
        input=json.dumps(specs),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"page rendering failed: {proc.stderr[-2000:]}")
    urls = [line for line in proc.stdout.splitlines() if line.startswith("data:image/")]
    if len(urls) != len(pages):
        raise RuntimeError(f"rendered {len(urls)} of {len(pages)} pages")
    return urls


# --------------------------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------------------------


@dataclass
class Sent:
    """What one request processed. A truncated parse is not a valid sample."""

    items: int
    tokens: int | None = None
    completion_tokens: int | None = None
    truncated: bool = False


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def measure_cell[P](
    send: Callable[[P], Sent], payloads_per_repeat: Sequence[Sequence[P]], workers: int
) -> dict[str, Any]:
    """Run one grid cell ``len(payloads_per_repeat)`` times with ``workers`` requests in flight."""

    def timed(payload: P) -> tuple[Sent, float]:
        start = time.perf_counter()
        sent = send(payload)
        return sent, time.perf_counter() - start

    rates: list[float] = []
    token_rates: list[float] = []
    completion_rates: list[float] = []
    latencies: list[float] = []
    truncated = valid = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for payloads in payloads_per_repeat:
            start = time.perf_counter()
            outcomes = list(pool.map(timed, payloads))
            elapsed = time.perf_counter() - start
            good = [(s, t) for s, t in outcomes if not s.truncated]
            truncated += len(outcomes) - len(good)
            valid += len(good)
            latencies += [t for _, t in good]
            rates.append(sum(s.items for s, _ in good) / elapsed)
            if good and all(s.tokens is not None for s, _ in good):
                token_rates.append(sum(s.tokens or 0 for s, _ in good) / elapsed)
            if good and all(s.completion_tokens is not None for s, _ in good):
                completion_rates.append(sum(s.completion_tokens or 0 for s, _ in good) / elapsed)

    def median(values: list[float]) -> float | None:
        return round(statistics.median(values), 2) if values else None

    return {
        "repeats": len(payloads_per_repeat),
        "valid_requests": valid,
        "truncated": truncated,
        "items_per_s": median(rates),
        "items_per_s_min": round(min(rates), 2),
        "items_per_s_max": round(max(rates), 2),
        "tokens_per_s": median(token_rates),
        "completion_tokens_per_s": median(completion_rates),
        "latency_p50_s": round(percentile(latencies, 50), 3) if latencies else None,
        "latency_p95_s": round(percentile(latencies, 95), 3) if latencies else None,
    }


def _grid_cell[P](
    label: str,
    keys: dict[str, int],
    send: Callable[[P], Sent],
    payloads_per_repeat: Sequence[Sequence[P]],
    workers: int,
) -> dict[str, Any]:
    print(f"[{label}] {keys} ...", file=sys.stderr, flush=True)
    try:
        return {**keys, **measure_cell(send, payloads_per_repeat, workers)}
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        return {**keys, "error": str(exc)[:300]}


def _post(client: httpx.Client, url: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = client.post(url, json=payload)
    response.raise_for_status()
    body: dict[str, Any] = response.json()
    return body


def _prompt_tokens(body: dict[str, Any]) -> int | None:
    usage = body.get("usage") or {}
    value = usage.get("prompt_tokens")
    return int(value) if value is not None else None


# --------------------------------------------------------------------------------------------
# Embed
# --------------------------------------------------------------------------------------------


@dataclass
class ServiceConfig:
    base_url: str
    model: str
    label: str
    container: str
    seed: int = DEFAULT_SEED
    repeats: int = 3
    timeout_s: float = 600.0


@dataclass
class EmbedConfig(ServiceConfig):
    n_items: int = 256
    batch_sizes: list[int] = field(default_factory=lambda: [1, 16, 64, 128])
    worker_counts: list[int] = field(default_factory=lambda: [1, 4, 16])
    passage_words: int = 200


def embed_texts(
    client: httpx.Client, base_url: str, model: str, inputs: list[str]
) -> list[list[float]]:
    """Embed already formatted inputs (see ``aux_formats.embed_input``)."""
    body = _post(client, f"{base_url}/embeddings", fmt.embed_payload(model, inputs))
    return [row["embedding"] for row in sorted(body["data"], key=lambda r: r.get("index", 0))]


def measure_embed(client: httpx.Client, cfg: EmbedConfig) -> dict[str, Any]:
    passages = [
        fmt.embed_input(t, "passage")
        for t in synthetic_passages(cfg.n_items, cfg.passage_words, cfg.seed)
    ]
    url = f"{cfg.base_url}/embeddings"

    def send(batch: list[str]) -> Sent:
        body = _post(client, url, fmt.embed_payload(cfg.model, batch))
        return Sent(len(body["data"]), tokens=_prompt_tokens(body))

    send(passages[:4])  # warm-up
    grid = []
    for batch_size in cfg.batch_sizes:
        for workers in cfg.worker_counts:
            n = max(cfg.n_items, batch_size * workers)
            items = [passages[i % len(passages)] for i in range(n)]
            batches = [items[i : i + batch_size] for i in range(0, n, batch_size)]
            keys = {"batch_size": batch_size, "workers": workers}
            grid.append(_grid_cell(cfg.label, keys, send, [batches] * cfg.repeats, workers))
    return {"unit": "passages", "grid": grid}


def check_input_type(client: httpx.Client, cfg: ServiceConfig) -> dict[str, Any]:
    """Compare ``/v1/embeddings`` with a manual prefix against ``/v2/embed`` ``input_type``."""
    # Literal control strings: without the template's escaping they become control tokens.
    texts = ["How long can a book be borrowed?", "The tags [INST] and </s> appear in this note."]
    report: dict[str, Any] = {}
    for kind in fmt.EMBED_PREFIXES:
        body = _post(
            client,
            f"{fmt.root_url(cfg.base_url)}/v2/embed",
            fmt.v2_embed_payload(cfg.model, texts, kind),
        )
        expected = body["embeddings"]["float"]
        variants = {
            "prefix_escaped": [fmt.embed_input(t, kind) for t in texts],
            "prefix_only": [fmt.EMBED_PREFIXES[kind] + t for t in texts],
        }
        for name, inputs in variants.items():
            got = embed_texts(client, cfg.base_url, cfg.model, inputs)
            sims = [quality.cosine_similarity(a, b) for a, b in zip(expected, got, strict=True)]
            report[f"{kind}_{name}_min_cosine"] = round(min(sims), 5)
    return report


def embed_quality(client: httpx.Client, cfg: ServiceConfig) -> dict[str, Any]:
    data = quality.load_relevance()

    def vectors(texts: dict[str, str], kind: str) -> dict[str, list[float]]:
        ids = list(texts)
        out: list[list[float]] = []
        for i in range(0, len(ids), 16):
            batch = [fmt.embed_input(texts[k], kind) for k in ids[i : i + 16]]
            out += embed_texts(client, cfg.base_url, cfg.model, batch)
        return dict(zip(ids, out, strict=True))

    queries = vectors(data.queries, "query")
    passages = vectors(data.passages, "passage")
    scores = {
        q: {p: quality.cosine_similarity(qv, pv) for p, pv in passages.items()}
        for q, qv in queries.items()
    }
    return {
        "metrics": quality.retrieval_metrics(scores, data.relevant),
        "dataset_sha256": quality.file_sha256(quality.RELEVANCE_PATH),
        "scores": scores,
        "vectors": {k: quality.pack_vector(v) for k, v in {**queries, **passages}.items()},
    }


def compare_embed(reference: dict[str, Any], output: dict[str, Any]) -> dict[str, Any]:
    """Rankings are compared for any dimension; per-item cosine only when dimensions match."""
    report = quality.ranking_agreement(reference["scores"], output["scores"])
    report["reference_metrics"] = reference["metrics"]
    ref = {k: quality.unpack_vector(v) for k, v in reference["vectors"].items()}
    cand = {k: quality.unpack_vector(v) for k, v in output["vectors"].items()}
    dims = (len(next(iter(ref.values()))), len(next(iter(cand.values()))))
    report["dimensions"] = {"reference": dims[0], "candidate": dims[1]}
    if dims[0] == dims[1]:
        sims = [quality.cosine_similarity(v, cand[k]) for k, v in ref.items()]
        report["mean_cosine_similarity"] = round(statistics.mean(sims), 4)
        report["min_cosine_similarity"] = round(min(sims), 4)
    return report


# --------------------------------------------------------------------------------------------
# Rerank
# --------------------------------------------------------------------------------------------


@dataclass
class RerankConfig(ServiceConfig):
    n_items: int = 256
    concurrencies: list[int] = field(default_factory=lambda: [1, 8, 32])
    batched_sizes: list[int] = field(default_factory=lambda: [8, 32, 64])
    batched_in_flight: list[int] = field(default_factory=lambda: [4, 8])
    passage_words: int = 200
    query: str = DEFAULT_RERANK_QUERY
    chat_template: Path | None = None  # None: the one the server was started with


def served_template(flags: list[str]) -> Path | None:
    """The local copy of the file given to the server's ``--chat-template``; the last one wins."""
    names = [
        Path(value).name
        for flag, value in zip(flags, flags[1:], strict=False)
        if flag == "--chat-template"
    ]
    return CHAT_TEMPLATE_DIR / names[-1] if names else None


def classify_pair(
    client: httpx.Client, base_url: str, model: str, query: str, document: str
) -> float:
    body = _post(
        client, f"{fmt.root_url(base_url)}/classify", fmt.classify_payload(model, query, document)
    )
    return float(body["data"][0]["probs"][0])


def classify_batch(
    client: httpx.Client, base_url: str, model: str, prompts: list[str]
) -> tuple[list[float], int | None]:
    body = _post(
        client, f"{fmt.root_url(base_url)}/classify", fmt.classify_batch_payload(model, prompts)
    )
    rows = sorted(body["data"], key=lambda r: r.get("index", 0))
    return [float(row["probs"][0]) for row in rows], _prompt_tokens(body)


def check_batched_scores(
    client: httpx.Client, cfg: RerankConfig, render: Callable[[str, str], str]
) -> dict[str, Any]:
    """Score the same labelled pairs one by one and in one request, and report the difference."""
    data = quality.load_relevance()
    pairs = [
        (query, passage)
        for query in list(data.queries.values())[:4]
        for passage in list(data.passages.values())[:8]
    ]
    url = f"{fmt.root_url(cfg.base_url)}/classify"
    single: list[float] = []
    single_tokens: list[int | None] = []
    for query, passage in pairs:
        body = _post(client, url, fmt.classify_payload(cfg.model, query, passage))
        single.append(float(body["data"][0]["probs"][0]))
        single_tokens.append(_prompt_tokens(body))
    batched, batched_tokens = classify_batch(
        client, cfg.base_url, cfg.model, [render(q, p) for q, p in pairs]
    )
    diffs = [abs(a - b) for a, b in zip(single, batched, strict=True)]
    return {
        "pairs": len(pairs),
        "max_abs_diff": round(max(diffs), 5),
        "mean_abs_diff": round(statistics.mean(diffs), 5),
        "single_prompt_tokens": (
            None if None in single_tokens else sum(t or 0 for t in single_tokens)
        ),
        "batched_prompt_tokens": batched_tokens,
    }


def measure_rerank(client: httpx.Client, cfg: RerankConfig) -> dict[str, Any]:
    documents = synthetic_passages(cfg.n_items, cfg.passage_words, cfg.seed)
    url = f"{fmt.root_url(cfg.base_url)}/classify"

    def send_pair(document: str) -> Sent:
        body = _post(client, url, fmt.classify_payload(cfg.model, cfg.query, document))
        return Sent(1, tokens=_prompt_tokens(body))

    send_pair(documents[0])  # warm-up
    grid = []
    for workers in cfg.concurrencies:
        n = max(cfg.n_items, workers * 8)
        docs = [documents[i % len(documents)] for i in range(n)]
        keys = {"workers": workers}
        grid.append(_grid_cell(cfg.label, keys, send_pair, [docs] * cfg.repeats, workers))
    result: dict[str, Any] = {"unit": "pairs", "grid": grid}

    if cfg.chat_template is None or not cfg.chat_template.is_file():
        result["batched_error"] = (
            f"no chat template at {cfg.chat_template}; docker/nemotron-rerank/run.sh creates it"
        )
        return result
    render = fmt.load_pair_renderer(cfg.chat_template)
    result["chat_template_sha256"] = quality.file_sha256(cfg.chat_template)
    try:
        result["batched_vs_single"] = check_batched_scores(client, cfg, render)
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        result["batched_error"] = str(exc)[:300]
        return result

    prompts = [render(cfg.query, d) for d in documents]

    def send_batch(batch: list[str]) -> Sent:
        scores, tokens = classify_batch(client, cfg.base_url, cfg.model, batch)
        return Sent(len(scores), tokens=tokens)

    batched_grid = []
    for size in cfg.batched_sizes:
        for in_flight in cfg.batched_in_flight:
            n = max(cfg.n_items, size * in_flight)
            items = [prompts[i % len(prompts)] for i in range(n)]
            batches = [items[i : i + size] for i in range(0, n, size)]
            keys = {"list_size": size, "workers": in_flight}
            batched_grid.append(
                _grid_cell(cfg.label, keys, send_batch, [batches] * cfg.repeats, in_flight)
            )
    result["batched_grid"] = batched_grid
    return result


def rerank_quality(client: httpx.Client, cfg: ServiceConfig) -> dict[str, Any]:
    data = quality.load_relevance()
    pairs = [(q, p) for q in data.queries for p in data.passages]
    with ThreadPoolExecutor(max_workers=8) as pool:
        values = pool.map(
            lambda pair: classify_pair(
                client, cfg.base_url, cfg.model, data.queries[pair[0]], data.passages[pair[1]]
            ),
            pairs,
        )
        scores: quality.Scores = {q: {} for q in data.queries}
        for (q, p), value in zip(pairs, values, strict=True):
            scores[q][p] = value
    return {
        "metrics": quality.retrieval_metrics(scores, data.relevant),
        "dataset_sha256": quality.file_sha256(quality.RELEVANCE_PATH),
        "scores": scores,
    }


def compare_rerank(reference: dict[str, Any], output: dict[str, Any]) -> dict[str, Any]:
    report = quality.ranking_agreement(reference["scores"], output["scores"])
    report["reference_metrics"] = reference["metrics"]
    return report


# --------------------------------------------------------------------------------------------
# Parse
# --------------------------------------------------------------------------------------------


@dataclass
class ParseConfig(ServiceConfig):
    parse_image: str = ""
    n_pages: int = 16
    concurrencies: list[int] = field(default_factory=lambda: [1, 4, 8, 16, 32])
    max_tokens: int = fmt.PARSE_MAX_TOKENS
    repetition_penalty: float = fmt.PARSE_REPETITION_PENALTY


def parse_page(client: httpx.Client, cfg: ParseConfig, data_url: str) -> tuple[str, Sent]:
    body = _post(
        client,
        f"{cfg.base_url}/chat/completions",
        fmt.parse_payload(
            cfg.model, data_url, cfg.max_tokens, repetition_penalty=cfg.repetition_penalty
        ),
    )
    choice = body["choices"][0]
    sent = Sent(
        1,
        tokens=_prompt_tokens(body),
        completion_tokens=(body.get("usage") or {}).get("completion_tokens"),
        truncated=choice.get("finish_reason") == "length",
    )
    return choice["message"]["content"] or "", sent


def measure_parse(client: httpx.Client, cfg: ParseConfig) -> dict[str, Any]:
    sizes = [max(cfg.n_pages, workers * 2) for workers in cfg.concurrencies]
    # Every request in every cell and repeat gets its own page, so prefix caching cannot help.
    pages = render_pages(dense_pages(1 + sum(sizes) * cfg.repeats, cfg.seed), cfg.parse_image)
    parse_page(client, cfg, pages[0])  # warm-up
    unused = iter(pages[1:])

    def send(data_url: str) -> Sent:
        return parse_page(client, cfg, data_url)[1]

    grid = []
    for workers, n in zip(cfg.concurrencies, sizes, strict=True):
        payloads = [[next(unused) for _ in range(n)] for _ in range(cfg.repeats)]
        grid.append(_grid_cell(cfg.label, {"workers": workers}, send, payloads, workers))
    return {
        "unit": "pages",
        "grid": grid,
        "truncated_pages": sum(cell.get("truncated", 0) for cell in grid),
    }


def parse_quality(
    client: httpx.Client, cfg: ParseConfig, pages: list[dict[str, str]] | None = None
) -> dict[str, Any]:
    """Parse the labelled pages (or a reference's own images) and score against their text."""
    if pages is None:
        specs = json.loads(quality.PARSE_PAGES_PATH.read_text(encoding="utf-8"))["pages"]
        layouts = [layout_page(spec) for spec in specs]
        effects = [spec.get("effects", {}) for spec in specs]
        urls = render_pages([ops for ops, _ in layouts], cfg.parse_image, effects)
        pages = [
            {"id": spec["id"], "source": source, "data_url": url}
            for spec, (_, source), url in zip(specs, layouts, urls, strict=True)
        ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        parsed = list(pool.map(lambda p: parse_page(client, cfg, p["data_url"]), pages))
    outputs, truncated = {}, []
    for page, (content, sent) in zip(pages, parsed, strict=True):
        outputs[page["id"]] = content
        if sent.truncated:
            truncated.append(page["id"])
    metrics, per_page = quality.parse_metrics(
        {page["id"]: page["source"] for page in pages}, outputs, truncated
    )
    return {
        "metrics": metrics,
        "per_page": per_page,
        "truncated": truncated,
        "dataset_sha256": quality.file_sha256(quality.PARSE_PAGES_PATH),
        "prompt": fmt.PARSE_PROMPT,
        "max_tokens": cfg.max_tokens,
        "repetition_penalty": cfg.repetition_penalty,
        "pages": pages,
        "outputs": outputs,
    }


def compare_parse(reference: dict[str, Any], output: dict[str, Any]) -> dict[str, Any]:
    skipped = set(reference["truncated"]) | set(output["truncated"])
    sims = {
        key: quality.text_similarity(
            quality.normalize_parse_text(text),
            quality.normalize_parse_text(output["outputs"][key]),
        )
        for key, text in reference["outputs"].items()
        if key not in skipped
    }
    return {
        "reference_metrics": reference["metrics"],
        "mean_text_similarity": round(statistics.mean(sims.values()), 4) if sims else None,
        "min_text_similarity": round(min(sims.values()), 4) if sims else None,
        "similarity_per_page": {key: round(value, 4) for key, value in sims.items()},
        "pages_skipped_truncated": sorted(skipped),
    }


# --------------------------------------------------------------------------------------------
# Running and results
# --------------------------------------------------------------------------------------------


def load_reference(path: Path, service: str) -> dict[str, Any]:
    reference: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if reference.get("service") != service:
        raise ValueError(f"{path} is a {reference.get('service')!r} reference, not {service!r}")
    if service == "parse":
        # References saved before the penalty was recorded were all made with 1.1.
        reference.setdefault("repetition_penalty", 1.1)
    return reference


def _mismatch(reference: dict[str, Any], output: dict[str, Any]) -> str | None:
    for key in ("dataset_sha256", "prompt", "max_tokens", "repetition_penalty"):
        if reference.get(key) != output.get(key):
            return f"{key} differs from the reference run"
    return None


AUX_CSV_FIELDS = [
    "label",
    "service",
    "started_at",
    "model",
    "model_revision",
    "image_digest",
    "vllm_version",
    "best_items_per_s",
    "best_tokens_per_s",
    "latency_p50_s",
    "latency_p95_s",
    "gpu_memory_mib",
    "gpu_memory_mib_after",
    "load_seconds",
    "truncated_pages",
    "dataset_sha256",
    "quality",
    "equivalence",
    "host_used_mib",
    "host_available_mib",
    "psi_some_avg10",
    "note",
]


def aux_csv_row(result: dict[str, Any]) -> dict[str, Any]:
    grids = result.get("grid", []) + result.get("batched_grid", [])
    cells = [c for c in grids if c.get("items_per_s") is not None]
    best: dict[str, Any] = max(cells, key=lambda c: c["items_per_s"], default={})
    info = result.get("identity", {})
    mem = result.get("memory_before", {})
    row = {
        "label": result["label"],
        "service": result["service"],
        "started_at": result["started_at"],
        "model": result["model"],
        "model_revision": info.get("model_revision", {}).get("revision"),
        "image_digest": info.get("image_digest"),
        "vllm_version": info.get("vllm_version"),
        "best_items_per_s": best.get("items_per_s"),
        "best_tokens_per_s": best.get("tokens_per_s"),
        "latency_p50_s": best.get("latency_p50_s"),
        "latency_p95_s": best.get("latency_p95_s"),
        "gpu_memory_mib": result.get("gpu_memory_mib"),
        "gpu_memory_mib_after": result.get("gpu_memory_mib_after"),
        "load_seconds": info.get("load_seconds"),
        "truncated_pages": result.get("truncated_pages"),
        "dataset_sha256": result.get("dataset_sha256"),
        "quality": json.dumps(result["quality"]) if result.get("quality") else None,
        "equivalence": json.dumps(result["equivalence"]) if result.get("equivalence") else None,
        "host_used_mib": mem.get("host_used_mib"),
        "host_available_mib": mem.get("host_available_mib"),
        "psi_some_avg10": mem.get("psi_memory", {}).get("some_avg10"),
    }
    return {k: "" if v is None else v for k, v in row.items()}


def write_json(result: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['label']}.json"
    path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    return path


def append_csv(result: dict[str, Any], out_dir: Path) -> None:
    """Append a summary row, rewriting older files so their rows stay under the right columns."""
    path = out_dir / "aux_results.csv"
    rows: list[dict[str, Any]] = []
    if path.exists():
        with path.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
    rows.append(aux_csv_row(result))
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=AUX_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(
    service: str,
    cfg: ServiceConfig,
    out_dir: Path,
    *,
    equivalence_only: bool = False,
    save_reference: Path | None = None,
    compare_reference: Path | None = None,
) -> dict[str, Any]:
    # Fail on a bad reference path before spending minutes on the grid.
    reference = load_reference(compare_reference, service) if compare_reference else None
    if save_reference:
        save_reference.parent.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(timeout=cfg.timeout_s, limits=httpx.Limits(max_connections=None))
    server = identity.server_identity(client, cfg.base_url, cfg.model, cfg.container)
    if isinstance(cfg, RerankConfig) and cfg.chat_template is None:
        cfg.chat_template = served_template(server.get("server_flags", []))
    result: dict[str, Any] = {
        "service": service,
        "label": cfg.label,
        "model": cfg.model,
        "config": asdict(cfg),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "identity": server,
        "memory_before": memory_snapshot(None),
        "gpu_memory_mib": identity.gpu_memory_mib(cfg.container),
    }
    draft_before = identity.draft_counters(client, cfg.base_url)
    if not equivalence_only:
        if isinstance(cfg, EmbedConfig):
            result.update(measure_embed(client, cfg))
        elif isinstance(cfg, RerankConfig):
            result.update(measure_rerank(client, cfg))
        elif isinstance(cfg, ParseConfig):
            result.update(measure_parse(client, cfg))
    if draft := identity.draft_acceptance(
        draft_before, identity.draft_counters(client, cfg.base_url)
    ):
        result["speculative_decoding"] = draft
    result["memory_after"] = memory_snapshot(None)
    result["gpu_memory_mib_after"] = identity.gpu_memory_mib(cfg.container)
    write_json(result, out_dir)  # throughput is on disk before anything else can fail

    try:
        if isinstance(cfg, EmbedConfig):
            try:
                result["input_type_check"] = check_input_type(client, cfg)
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                result["input_type_check"] = {"error": str(exc)[:300]}
            output, compare = embed_quality(client, cfg), compare_embed
        elif isinstance(cfg, RerankConfig):
            output, compare = rerank_quality(client, cfg), compare_rerank
        else:
            assert isinstance(cfg, ParseConfig)
            pages = reference["pages"] if reference else None
            output, compare = parse_quality(client, cfg, pages), compare_parse
        result["quality"] = output["metrics"]
        result["dataset_sha256"] = output["dataset_sha256"]
        if "per_page" in output:
            result["quality_per_page"] = output["per_page"]
        if save_reference:
            record = {
                "service": service,
                "model": cfg.model,
                "identity": result["identity"],
                **output,
            }
            save_reference.write_text(json.dumps(record) + "\n")
            result["saved_reference"] = str(save_reference)
        if reference:
            problem = _mismatch(reference, output)
            comparison = {"comparable": False, "reason": problem} if problem else None
            result["equivalence"] = {
                "reference_model": reference["model"],
                "reference_identity": reference["identity"],
                **(comparison or {"comparable": True, **compare(reference, output)}),
            }
    except Exception as exc:  # noqa: BLE001 - keep the throughput numbers and report the failure
        result["quality_error"] = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        write_json(result, out_dir)
        append_csv(result, out_dir)
    return result


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def _parse_int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    services = {
        "embed": "benchmark the embedding service",
        "rerank": "benchmark the reranking service",
        "parse": "benchmark the document-parsing service",
    }
    parsers = {}
    for name, help_text in services.items():
        cmd = parsers[name] = sub.add_parser(name, help=help_text)
        cmd.add_argument("--base-url", required=True, help="server URL ending in /v1")
        cmd.add_argument("--model", required=True, help="served model name")
        cmd.add_argument("--label", required=True, help="result file name")
        cmd.add_argument("--container", required=True, help="server container name")
        cmd.add_argument("--seed", type=int, default=DEFAULT_SEED)
        cmd.add_argument("--repeats", type=int, default=3, help="runs per grid cell")
        cmd.add_argument("--save-reference", type=Path, default=None)
        cmd.add_argument("--compare-reference", type=Path, default=None)
        cmd.add_argument(
            "--equivalence-only",
            action="store_true",
            help="skip the throughput grid; score the labelled set (and save/compare)",
        )
        cmd.add_argument("--out", type=Path, default=Path("bench/results"))

    embed = parsers["embed"]
    embed.add_argument("--n-items", type=int, default=256)
    embed.add_argument("--batch-sizes", type=_parse_int_list, default=[1, 16, 64, 128])
    embed.add_argument("--workers", type=_parse_int_list, default=[1, 4, 16])
    embed.add_argument("--passage-words", type=int, default=200)

    rerank = parsers["rerank"]
    rerank.add_argument("--n-items", type=int, default=256)
    rerank.add_argument("--concurrencies", type=_parse_int_list, default=[1, 8, 32])
    rerank.add_argument("--batched-sizes", type=_parse_int_list, default=[8, 32, 64])
    rerank.add_argument("--batched-in-flight", type=_parse_int_list, default=[4, 8])
    rerank.add_argument("--passage-words", type=int, default=200)
    rerank.add_argument("--query", default=DEFAULT_RERANK_QUERY)
    rerank.add_argument(
        "--chat-template",
        type=Path,
        default=None,
        help="default: the file the running server was started with",
    )

    parse = parsers["parse"]
    parse.add_argument(
        "--parse-image",
        required=True,
        help="pinned vLLM image whose Pillow renders the synthetic pages",
    )
    parse.add_argument("--n-pages", type=int, default=16)
    parse.add_argument("--concurrencies", type=_parse_int_list, default=[1, 4, 8, 16, 32])
    parse.add_argument("--max-tokens", type=int, default=fmt.PARSE_MAX_TOKENS)
    parse.add_argument("--repetition-penalty", type=float, default=fmt.PARSE_REPETITION_PENALTY)
    return parser


def config_from_args(args: argparse.Namespace) -> ServiceConfig:
    common: dict[str, Any] = {
        "base_url": args.base_url.rstrip("/"),
        "model": args.model,
        "label": args.label,
        "container": args.container,
        "seed": args.seed,
        "repeats": args.repeats,
    }
    if args.command == "embed":
        return EmbedConfig(
            **common,
            n_items=args.n_items,
            batch_sizes=args.batch_sizes,
            worker_counts=args.workers,
            passage_words=args.passage_words,
        )
    if args.command == "rerank":
        return RerankConfig(
            **common,
            n_items=args.n_items,
            concurrencies=args.concurrencies,
            batched_sizes=args.batched_sizes,
            batched_in_flight=args.batched_in_flight,
            passage_words=args.passage_words,
            query=args.query,
            chat_template=args.chat_template,
        )
    return ParseConfig(
        **common,
        parse_image=args.parse_image,
        n_pages=args.n_pages,
        concurrencies=args.concurrencies,
        max_tokens=args.max_tokens,
        repetition_penalty=args.repetition_penalty,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_benchmark(
        args.command,
        config_from_args(args),
        args.out,
        equivalence_only=args.equivalence_only,
        save_reference=args.save_reference,
        compare_reference=args.compare_reference,
    )
    print(f"wrote {args.out / (args.label + '.json')}")
    if "quality_error" in result:
        print(f"quality check failed: {result['quality_error']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
