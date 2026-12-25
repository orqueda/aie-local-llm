import json
import math
import re

import pytest

from bench import aux_quality as q


def test_cosine_similarity() -> None:
    assert q.cosine_similarity([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)
    assert q.cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert q.cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    with pytest.raises(ValueError, match="length mismatch"):
        q.cosine_similarity([1.0], [1.0, 2.0])


def test_spearman_correlation_orderings_ties_and_constants() -> None:
    assert q.spearman_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert q.spearman_correlation([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # Ties get average ranks: Pearson of [1.5, 1.5, 3] and [1, 2, 3].
    assert q.spearman_correlation([1, 1, 2], [1, 2, 3]) == pytest.approx(math.sqrt(3) / 2)
    assert q.spearman_correlation([1, 1, 1], [1, 2, 3]) == 0.0
    assert q.spearman_correlation([1], [2]) == 1.0
    with pytest.raises(ValueError, match="length mismatch"):
        q.spearman_correlation([1, 2], [1])


def test_topk_overlap() -> None:
    assert q.topk_overlap(["a", "b", "c"], ["a", "c", "b"], 2) == 0.5
    assert q.topk_overlap(["a"], ["a"], 10) == 1.0
    assert q.topk_overlap([], [], 5) == 1.0


def test_label_metrics() -> None:
    ranked = ["x", "a", "y", "b"]
    assert q.recall_at_k(ranked, {"a", "b"}, 1) == 0.0
    assert q.recall_at_k(ranked, {"a", "b"}, 2) == 0.5
    assert q.reciprocal_rank(ranked, {"a", "b"}) == 0.5
    assert q.reciprocal_rank(ranked, {"z"}) == 0.0
    assert q.ndcg_at_k(["a", "b"], {"a", "b"}, 10) == pytest.approx(1.0)
    assert q.ndcg_at_k(ranked, {"a"}, 10) == pytest.approx(1 / math.log2(3))


def test_retrieval_metrics_and_agreement_drop_for_a_reversed_ranking() -> None:
    reference = {"q1": {"a": 3.0, "b": 2.0, "c": 1.0, "d": 0.0}}
    degraded = {"q1": {key: -value for key, value in reference["q1"].items()}}
    relevant = {"q1": {"a"}}
    assert q.retrieval_metrics(reference, relevant)["mrr"] == 1.0
    assert q.retrieval_metrics(degraded, relevant)["mrr"] == 0.25
    assert q.ranking_agreement(reference, reference, k=2)["topk_overlap_mean"] == 1.0
    worse = q.ranking_agreement(reference, degraded, k=2)
    assert worse["spearman_mean"] == -1.0
    assert worse["topk_overlap_mean"] == 0.0


def test_agreement_ignores_score_scale() -> None:
    reference = {"q1": {"a": 0.9, "b": 0.5, "c": 0.1}}
    rescaled = {"q1": {"a": 4.0, "b": -1.0, "c": -7.0}}
    assert q.ranking_agreement(reference, rescaled, k=1)["spearman_mean"] == 1.0


RAW = (
    "<x_0.1><y_0.1>## Invoice 2041<x_0.9><y_0.2><class_Title>\n"
    "<x_0.1><y_0.3>\\begin{tabular}{ll} Item & Total \\\\ \\hline Bell & 30.00 \\\\ "
    "\\end{tabular}<x_0.9><y_0.6><class_Table></s>"
)


def test_normalize_parse_text_strips_tokens_and_table_markup() -> None:
    assert q.normalize_parse_text(RAW) == "Invoice 2041 Item Total Bell 30.00"
    assert q.normalize_parse_text("| a | b |\n|---|---|\n| c | d |") == "a b c d"
    assert q.normalize_parse_text("<tr><td>a</td><td>b</td></tr>") == "a b"


def test_normalize_parse_text_unwraps_table_header_cells() -> None:
    cells = "\\thead{Item} & \\textbf{Total}\\\\\nBell & 30.00\\\\\n"
    raw = "\\begin{tabular}{cc}\n" + cells + "\\end{tabular}"
    assert q.normalize_parse_text(raw) == "Item Total Bell 30.00"


def test_character_error_rate_rises_with_damage() -> None:
    source = "Invoice 2041\nItem Total\nBell 30.00"
    assert q.character_error_rate(source, RAW) == 0.0
    wrong_number = q.character_error_rate(source, RAW.replace("30.00", "80.00"))
    half_missing = q.character_error_rate(source, "Invoice 2041")
    assert 0 < wrong_number < half_missing
    assert q.edit_distance("kitten", "sitting") == 3


def test_reordering_costs_cer_but_no_words_and_omission_costs_words() -> None:
    source = "Total 9\nalpha beta\ngamma delta"
    reordered = "alpha beta gamma delta Total 9"
    assert q.character_error_rate(source, reordered) > 0.3
    assert q.word_errors(source, reordered) == (0.0, 0.0)
    missed, added = q.word_errors(source, "Total 9 alpha beta")
    assert missed == pytest.approx(2 / 6) and added == 0.0
    missed, added = q.word_errors(source, source + " extra")
    assert missed == 0.0 and added == pytest.approx(1 / 6)


def test_parse_metrics_skips_truncated_pages() -> None:
    metrics, pages = q.parse_metrics({"a": "one two", "b": "x"}, {"a": "one", "b": ""}, ["b"])
    assert list(pages) == ["a"]
    assert metrics["mean_words_missed"] == 0.5 and metrics["truncated_pages"] == 1
    assert q.parse_metrics({"b": "x"}, {"b": ""}, ["b"])[0]["mean_cer"] is None


def test_text_similarity() -> None:
    assert q.text_similarity("abc", "abc") == 1.0
    assert q.text_similarity("abcdef", "zzzzzz") < 0.3


def test_vector_packing_round_trip() -> None:
    vector = [0.0123, -0.4567, 0.0]
    assert q.unpack_vector(q.pack_vector(vector)) == pytest.approx(vector, abs=1e-3)


def test_relevance_set_is_well_formed() -> None:
    data = q.load_relevance()
    topics = json.loads(q.RELEVANCE_PATH.read_text())["topics"]
    assert 20 <= len(data.queries) <= 30
    assert len(data.passages) == sum(len(t["passages"]) for t in topics), "passage ids repeat"
    assert len(data.queries) == sum(len(t["queries"]) for t in topics), "query ids repeat"
    for topic in topics:
        ids = {p["id"] for p in topic["passages"]}
        for query in topic["queries"]:
            relevant = set(query["relevant"])
            assert relevant <= ids and 1 <= len(relevant) <= 2
            assert len(ids - relevant) >= 6, "a query needs near misses"


def test_word_overlap_does_not_solve_the_queries() -> None:
    data = q.load_relevance()

    def words(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    scores = {
        qid: {
            pid: len(words(query) & words(passage)) / math.sqrt(len(words(passage)))
            for pid, passage in data.passages.items()
        }
        for qid, query in data.queries.items()
    }
    metrics = q.retrieval_metrics(scores, data.relevant)
    print(metrics)
    assert metrics["recall@1"] < 0.4
