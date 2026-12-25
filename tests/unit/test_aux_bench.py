import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from bench import aux_bench as ab

Handler = Callable[[httpx.Request], httpx.Response]

# --------------------------------------------------------------------------------------------
# Pure equivalence-check functions
# --------------------------------------------------------------------------------------------


def test_cosine_similarity_identical_vectors_is_one() -> None:
    assert ab.cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors_is_zero() -> None:
    assert ab.cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_similarity_opposite_vectors_is_negative_one() -> None:
    assert ab.cosine_similarity([1.0, 2.0], [-1.0, -2.0]) == pytest.approx(-1.0)


def test_cosine_similarity_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        ab.cosine_similarity([1.0, 2.0], [1.0])


def test_cosine_similarity_zero_vector_is_zero_not_nan() -> None:
    assert ab.cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0


def test_topk_overlap_full_overlap() -> None:
    assert ab.topk_overlap([3, 1, 2, 0], [3, 1, 2, 0], k=2) == pytest.approx(1.0)


def test_topk_overlap_partial_overlap() -> None:
    # ref top-2: {3, 1}; cand top-2: {3, 0} -> overlap 1/2
    assert ab.topk_overlap([3, 1, 2, 0], [3, 0, 2, 1], k=2) == pytest.approx(0.5)


def test_topk_overlap_k_larger_than_list_clamps() -> None:
    assert ab.topk_overlap([0, 1], [1, 0], k=10) == pytest.approx(1.0)


def test_topk_overlap_empty_lists_is_one() -> None:
    assert ab.topk_overlap([], [], k=5) == 1.0


def test_spearman_correlation_identical_is_one() -> None:
    assert ab.spearman_correlation([1.0, 5.0, 2.0, 9.0], [1.0, 5.0, 2.0, 9.0]) == pytest.approx(1.0)


def test_spearman_correlation_reversed_is_negative_one() -> None:
    assert ab.spearman_correlation([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]) == pytest.approx(
        -1.0
    )


def test_spearman_correlation_handles_ties() -> None:
    # Should not raise and should stay within [-1, 1].
    value = ab.spearman_correlation([1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 2.0, 3.0])
    assert -1.0 <= value <= 1.0


def test_spearman_correlation_single_item_is_one() -> None:
    assert ab.spearman_correlation([1.0], [5.0]) == 1.0


def test_spearman_correlation_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        ab.spearman_correlation([1.0, 2.0], [1.0])


def test_text_similarity_identical_is_one() -> None:
    assert ab.text_similarity("hello world", "hello world") == pytest.approx(1.0)


def test_text_similarity_completely_different_is_low() -> None:
    assert ab.text_similarity("abcdef", "zzzzzz") < 0.3


# --------------------------------------------------------------------------------------------
# Synthetic data
# --------------------------------------------------------------------------------------------


def test_synthetic_passages_deterministic_per_seed() -> None:
    assert ab.synthetic_passages(5, 10, seed=7) == ab.synthetic_passages(5, 10, seed=7)
    assert ab.synthetic_passages(5, 10, seed=7) != ab.synthetic_passages(5, 10, seed=8)


def test_synthetic_passages_word_count() -> None:
    passages = ab.synthetic_passages(3, 12, seed=1)
    assert len(passages) == 3
    assert all(len(p.split()) == 12 for p in passages)


# --------------------------------------------------------------------------------------------
# HTTP-backed measurement, via httpx.MockTransport (no network, no GPU)
# --------------------------------------------------------------------------------------------


def make_client(handler: Handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://fake")


def _route(request: httpx.Request, routes: dict[str, Handler]) -> httpx.Response:
    path = request.url.path
    for suffix, fn in routes.items():
        if path.endswith(suffix):
            return fn(request)
    raise AssertionError(f"unexpected path: {path}")


def test_measure_embed_grid_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    def tokenize(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"count": 7})

    def embeddings(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return httpx.Response(
            200, json={"data": [{"embedding": [0.1, 0.2]} for _ in body["input"]]}
        )

    def handler(req: httpx.Request) -> httpx.Response:
        return _route(req, {"/tokenize": tokenize, "/embeddings": embeddings})

    client = make_client(handler)
    monkeypatch.setattr(httpx, "Client", lambda timeout=None: client)

    cfg = ab.EmbedConfig(
        base_url="http://fake",
        model="m",
        label="t",
        n_items=4,
        batch_sizes=[1, 2],
        worker_counts=[1],
    )
    result = ab.measure_embed(cfg)
    assert result["tokens_per_item"] == 7
    assert len(result["grid"]) == 2
    assert {row["batch_size"] for row in result["grid"]} == {1, 2}
    assert all(row["items_per_s"] > 0 for row in result["grid"])


def test_measure_rerank_grid_and_batched_input(monkeypatch: pytest.MonkeyPatch) -> None:
    def tokenize(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"count": 5})

    def classify(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "input" in body:
            return httpx.Response(200, json={"data": [{"probs": [0.5]} for _ in body["input"]]})
        return httpx.Response(200, json={"data": [{"probs": [-1.2]}]})

    def handler(req: httpx.Request) -> httpx.Response:
        return _route(req, {"/tokenize": tokenize, "/classify": classify})

    client = make_client(handler)
    monkeypatch.setattr(httpx, "Client", lambda timeout=None: client)

    cfg = ab.RerankConfig(
        base_url="http://fake", model="m", label="t", n_items=4, concurrencies=[1]
    )
    result = ab.measure_rerank(cfg)
    assert result["tokens_per_item"] == 5
    assert len(result["grid"]) == 1
    assert result["batched_input"]["n"] == cfg.n_items


def test_measure_rerank_batched_input_records_error_when_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def tokenize(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"count": 5})

    def classify(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "input" in body:
            return httpx.Response(400, json={"error": "unsupported"})
        return httpx.Response(200, json={"data": [{"probs": [-1.0]}]})

    def handler(req: httpx.Request) -> httpx.Response:
        return _route(req, {"/tokenize": tokenize, "/classify": classify})

    client = make_client(handler)
    monkeypatch.setattr(httpx, "Client", lambda timeout=None: client)

    cfg = ab.RerankConfig(
        base_url="http://fake", model="m", label="t", n_items=4, concurrencies=[1]
    )
    result = ab.measure_rerank(cfg)
    assert "error" in result["batched_input"]


def test_measure_parse_grid_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    def chat(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "parsed text"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
        )

    def handler(req: httpx.Request) -> httpx.Response:
        return _route(req, {"/chat/completions": chat})

    client = make_client(handler)
    monkeypatch.setattr(httpx, "Client", lambda timeout=None: client)
    monkeypatch.setattr(ab, "synthetic_page_data_urls", lambda n, image, seed: ["data:x"] * n)

    cfg = ab.ParseConfig(
        base_url="http://fake",
        model="m",
        label="t",
        parse_image="img",
        n_pages=2,
        concurrencies=[1],
    )
    result = ab.measure_parse(cfg)
    assert len(result["grid"]) == 1
    row = result["grid"][0]
    assert row["avg_prompt_tokens"] == 100
    assert row["avg_completion_tokens"] == 20


# --------------------------------------------------------------------------------------------
# Reference save/compare round trips
# --------------------------------------------------------------------------------------------


def test_embed_reference_round_trip_self_consistent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def embeddings(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return httpx.Response(
            200, json={"data": [{"embedding": [1.0, 2.0, 3.0]} for _ in body["input"]]}
        )

    def handler(req: httpx.Request) -> httpx.Response:
        return _route(req, {"/embeddings": embeddings})

    client = make_client(handler)
    monkeypatch.setattr(httpx, "Client", lambda timeout=None: client)

    cfg = ab.EmbedConfig(base_url="http://fake", model="m", label="t")
    ref_path = tmp_path / "ref.json"
    ab.save_embed_reference(cfg, ["a", "b"], ref_path)
    comparison = ab.compare_embed_reference(cfg, ref_path)
    assert comparison["comparable"] is True
    assert comparison["mean_cosine_similarity"] == pytest.approx(1.0)


def test_embed_reference_flags_dimension_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(
        json.dumps({"model": "ref-model", "texts": ["a"], "embeddings": [[1.0, 2.0]]})
    )

    def embeddings(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": [1.0, 2.0, 3.0]}]})

    def handler(req: httpx.Request) -> httpx.Response:
        return _route(req, {"/embeddings": embeddings})

    client = make_client(handler)
    monkeypatch.setattr(httpx, "Client", lambda timeout=None: client)

    cfg = ab.EmbedConfig(base_url="http://fake", model="m", label="t")
    comparison = ab.compare_embed_reference(cfg, ref_path)
    assert comparison["comparable"] is False


def test_rerank_reference_round_trip_self_consistent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def classify(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"probs": [-2.0]}]})

    def handler(req: httpx.Request) -> httpx.Response:
        return _route(req, {"/classify": classify})

    client = make_client(handler)
    monkeypatch.setattr(httpx, "Client", lambda timeout=None: client)

    cfg = ab.RerankConfig(base_url="http://fake", model="m", label="t")
    ref_path = tmp_path / "ref.json"
    ab.save_rerank_reference(cfg, ["doc a", "doc b", "doc c"], ref_path)
    comparison = ab.compare_rerank_reference(cfg, ref_path)
    assert comparison["spearman"] == pytest.approx(1.0)
    assert comparison["topk_overlap"] == pytest.approx(1.0)


def test_parse_reference_round_trip_self_consistent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def chat(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Invoice Total:42.50 USD"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    def handler(req: httpx.Request) -> httpx.Response:
        return _route(req, {"/chat/completions": chat})

    client = make_client(handler)
    monkeypatch.setattr(httpx, "Client", lambda timeout=None: client)

    cfg = ab.ParseConfig(base_url="http://fake", model="m", label="t", parse_image="img")
    ref_path = tmp_path / "ref.json"
    ab.save_parse_reference(cfg, ["data:a", "data:b"], ref_path)
    comparison = ab.compare_parse_reference(cfg, ref_path)
    assert comparison["mean_text_similarity"] == pytest.approx(1.0)


# --------------------------------------------------------------------------------------------
# Results writing
# --------------------------------------------------------------------------------------------


def test_aux_csv_row_embed() -> None:
    result = {
        "label": "embed-t",
        "service": "embed",
        "started_at": "2026-01-01T00:00:00",
        "model": "m",
        "grid": [
            {"batch_size": 1, "workers": 1, "items_per_s": 9.4, "tokens_per_s": 1900.0},
            {"batch_size": 16, "workers": 4, "items_per_s": 23.1, "tokens_per_s": 4600.0},
        ],
        "memory_before": {"host_used_mib": 1000, "host_available_mib": 50000},
    }
    row = ab.aux_csv_row(result)
    assert row["best_items_per_s"] == 23.1
    assert row["best_tokens_per_s"] == 4600.0
    assert row["host_available_mib"] == 50000


def test_write_aux_results_json_and_csv(tmp_path: Path) -> None:
    result = {
        "label": "rerank-t",
        "service": "rerank",
        "started_at": "2026-01-01T00:00:00",
        "model": "m",
        "grid": [{"workers": 1, "pairs_per_s": 7.5, "tokens_per_s": 1000.0}],
        "memory_before": {},
    }
    ab.write_aux_results(result, tmp_path)
    ab.write_aux_results({**result, "label": "rerank-u"}, tmp_path)
    assert json.loads((tmp_path / "rerank-t.json").read_text())["label"] == "rerank-t"
    lines = (tmp_path / "aux_results.csv").read_text().splitlines()
    assert lines[0].startswith("label,")
    assert len(lines) == 3


# --------------------------------------------------------------------------------------------
# Synthetic page generation and CLI
# --------------------------------------------------------------------------------------------


def test_ensure_image_present_raises_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeCompleted:
        returncode = 1

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: FakeCompleted(),  # noqa: ARG005
    )
    with pytest.raises(RuntimeError, match="not pulled locally"):
        ab.ensure_image_present("some/image:tag")


def test_ensure_image_present_passes_when_found(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeCompleted:
        returncode = 0

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: FakeCompleted(),  # noqa: ARG005
    )
    ab.ensure_image_present("some/image:tag")  # should not raise


def test_cli_rejects_missing_required_args() -> None:
    with pytest.raises(SystemExit):
        ab.build_parser().parse_args(["embed", "--base-url", "http://x"])


def test_cli_embed_parses_grids() -> None:
    args = ab.build_parser().parse_args(
        [
            "embed",
            "--base-url",
            "http://x",
            "--model",
            "m",
            "--label",
            "l",
            "--batch-sizes",
            "1,2,4",
            "--workers",
            "1,8",
        ]
    )
    assert args.batch_sizes == [1, 2, 4]
    assert args.workers == [1, 8]


def test_cli_parse_requires_parse_image() -> None:
    with pytest.raises(SystemExit):
        ab.build_parser().parse_args(
            ["parse", "--base-url", "http://x", "--model", "m", "--label", "l"]
        )
