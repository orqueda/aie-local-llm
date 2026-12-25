"""Quality measures and labelled synthetic data for the embedder, reranker and parser.

No pass/fail thresholds are applied here: every function returns numbers.
"""

from __future__ import annotations

import base64
import difflib
import hashlib
import json
import math
import re
import statistics
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).parent / "data"
RELEVANCE_PATH = DATA_DIR / "relevance.json"
PARSE_PAGES_PATH = DATA_DIR / "parse_pages.json"

Scores = dict[str, dict[str, float]]  # query id -> passage id -> score

# --------------------------------------------------------------------------------------------
# Similarity and ranking
# --------------------------------------------------------------------------------------------


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"vector length mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for idx in order[i : j + 1]:
            ranks[idx] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman_correlation(a: list[float], b: list[float]) -> float:
    """Pearson correlation of the ranks, so ties are handled; 0.0 if one side is constant."""
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    if len(a) < 2:
        return 1.0
    ra, rb = _ranks(a), _ranks(b)
    if len(set(ra)) == 1 or len(set(rb)) == 1:
        return 0.0
    return statistics.correlation(ra, rb)


def topk_overlap(ref_order: list[str], cand_order: list[str], k: int) -> float:
    """Fraction of the reference's top-``k`` entries also in the candidate's top-``k``."""
    k = min(k, len(ref_order), len(cand_order))
    if k == 0:
        return 1.0
    return len(set(ref_order[:k]) & set(cand_order[:k])) / k


def rank_ids(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda key: (-scores[key], key))


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    return next((1 / i for i, item in enumerate(ranked, 1) if item in relevant), 0.0)


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    gain = sum(1 / math.log2(i + 1) for i, item in enumerate(ranked[:k], 1) if item in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return gain / ideal


def retrieval_metrics(scores: Scores, relevant: dict[str, set[str]]) -> dict[str, float]:
    ranked = {qid: rank_ids(scores[qid]) for qid in relevant}
    per_query = {
        "recall@1": [recall_at_k(ranked[q], relevant[q], 1) for q in relevant],
        "recall@5": [recall_at_k(ranked[q], relevant[q], 5) for q in relevant],
        "mrr": [reciprocal_rank(ranked[q], relevant[q]) for q in relevant],
        "ndcg@10": [ndcg_at_k(ranked[q], relevant[q], 10) for q in relevant],
    }
    return {name: round(statistics.mean(values), 4) for name, values in per_query.items()}


def ranking_agreement(reference: Scores, candidate: Scores, k: int = 5) -> dict[str, Any]:
    """Per-query agreement of two rankings. Scores need not be on the same scale or dimension."""
    rhos, overlaps = [], []
    for qid, ref in reference.items():
        ids = sorted(ref)
        cand = candidate[qid]
        rhos.append(spearman_correlation([ref[i] for i in ids], [cand[i] for i in ids]))
        overlaps.append(topk_overlap(rank_ids(ref), rank_ids(cand), k))
    return {
        "k": k,
        "spearman_mean": round(statistics.mean(rhos), 4),
        "spearman_min": round(min(rhos), 4),
        "topk_overlap_mean": round(statistics.mean(overlaps), 4),
        "topk_overlap_min": round(min(overlaps), 4),
    }


# --------------------------------------------------------------------------------------------
# Parse output
# --------------------------------------------------------------------------------------------


def normalize_parse_text(text: str) -> str:
    """Reduce parser output (box/class tokens, markdown, LaTeX or HTML tables) to its words."""
    text = re.sub(r"<(?:x|y)_[\d.]+>|<class_[^>]*>|</?s>|<tbc>", " ", text)
    text = re.sub(
        r"\\begin\{tabular\}\{[^}]*\}|\\end\{tabular\}|\\hline|\\cline\{[^}]*\}", " ", text
    )
    text = re.sub(r"\\multi(?:column|row)\{[^}]*\}\{[^}]*\}", " ", text)
    # Cell wrappers such as \thead{..} or \textbf{..} keep their contents.
    text = re.sub(r"\\(?:thead|makecell|textbf|textit)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"</?(?:table|thead|tbody|tr|td|th|br|sup|sub)\b[^>]*>", " ", text)
    text = text.replace("\\\\", " ").replace("&", " ")
    text = re.sub(r"\\([%$_#])", r"\1", text)  # LaTeX escapes
    text = re.sub(r"(?m)^\s*#{1,6}\s+", "", text)
    text = re.sub(r"(?m)^\s*\|?[\s:|-]*-{3}[\s:|-]*$", " ", text)
    text = text.replace("|", " ").replace("**", "")
    return " ".join(text.split())


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def character_error_rate(source: str, output: str) -> float:
    """Edits needed to turn the normalized output into the source, per source character."""
    ref, hyp = normalize_parse_text(source), normalize_parse_text(output)
    return edit_distance(ref, hyp) / max(len(ref), 1)


def word_errors(source: str, output: str) -> tuple[float, float]:
    """Source words missing from the output, and extra words in it, ignoring order.

    Both are fractions of the source word count. Unlike the character error rate, a block written
    in a different order costs nothing here.
    """
    ref = Counter(normalize_parse_text(source).split())
    hyp = Counter(normalize_parse_text(output).split())
    total = max(sum(ref.values()), 1)
    return sum((ref - hyp).values()) / total, sum((hyp - ref).values()) / total


def parse_metrics(
    sources: dict[str, str], outputs: dict[str, str], truncated: list[str]
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """Overall and per-page scores; truncated pages are counted but not scored."""
    pages = {}
    for key, source in sources.items():
        if key not in truncated:
            missed, added = word_errors(source, outputs[key])
            pages[key] = {
                "cer": round(character_error_rate(source, outputs[key]), 4),
                "words_missed": round(missed, 4),
                "words_added": round(added, 4),
            }

    def mean(name: str) -> float | None:
        return round(statistics.mean(p[name] for p in pages.values()), 4) if pages else None

    metrics = {
        "mean_cer": mean("cer"),
        "max_cer": max((p["cer"] for p in pages.values()), default=None),
        "mean_words_missed": mean("words_missed"),
        "mean_words_added": mean("words_added"),
        "truncated_pages": len(truncated),
    }
    return metrics, pages


def text_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


# --------------------------------------------------------------------------------------------
# Data files and references
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RelevanceSet:
    passages: dict[str, str]
    queries: dict[str, str]
    relevant: dict[str, set[str]]


def load_relevance(path: Path = RELEVANCE_PATH) -> RelevanceSet:
    topics = json.loads(path.read_text(encoding="utf-8"))["topics"]
    queries = [q for t in topics for q in t["queries"]]
    return RelevanceSet(
        passages={p["id"]: p["text"] for t in topics for p in t["passages"]},
        queries={q["id"]: q["text"] for q in queries},
        relevant={q["id"]: set(q["relevant"]) for q in queries},
    )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack_vector(vector: list[float]) -> str:
    """float16, base64: small enough to commit, and finer-grained than BF16 model output."""
    return base64.b64encode(struct.pack(f"<{len(vector)}e", *vector)).decode()


def unpack_vector(data: str) -> list[float]:
    raw = base64.b64decode(data)
    return list(struct.unpack(f"<{len(raw) // 2}e", raw))
