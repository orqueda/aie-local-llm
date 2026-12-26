import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from bench import aux_bench as ab
from bench import aux_formats as fmt
from bench import aux_identity as identity
from bench import aux_quality as quality

# A stand-in for the model's chat template, with the same shape.
TEMPLATE = (
    "{%- if messages | length != 2 -%}{{- raise_exception('need a pair') -}}{%- endif -%}\n"
    "query: {{ messages[0]['content'][0]['text'] | replace('[', '[\\u200c') }}\n\n"
    "passage: {{ messages[1]['content'][0]['text'] | replace('[', '[\\u200c') }}"
)

# --------------------------------------------------------------------------------------------
# Request formats
# --------------------------------------------------------------------------------------------


def test_embed_input_adds_prefix_and_escapes_markers() -> None:
    assert fmt.embed_input("a [b] <c>", "query") == "query: a [\u200cb] <\u200cc>"
    assert fmt.embed_input("d", "passage") == "passage: d"
    assert fmt.embed_payload("m", ["x"]) == {
        "model": "m",
        "input": ["x"],
        "add_special_tokens": False,
    }
    assert fmt.v2_embed_payload("m", ["t"], "passage")["input_type"] == "document"


def test_single_and_batched_classify_send_the_same_flags() -> None:
    single = fmt.classify_payload("m", "q", "d")
    batched = fmt.classify_batch_payload("m", ["p"])
    for flag in ("add_special_tokens", "use_activation"):
        assert single[flag] is False and batched[flag] is False


def test_parse_payload_uses_task_prompt_before_the_image() -> None:
    payload = fmt.parse_payload("m", "data:image/png;base64,AA")
    content = payload["messages"][0]["content"]
    assert [part["type"] for part in content] == ["text", "image_url"]
    assert content[0]["text"] == fmt.PARSE_PROMPT
    assert payload["temperature"] == 0 and payload["top_k"] == 1
    assert payload["repetition_penalty"] == 1.0
    assert payload["skip_special_tokens"] is False
    assert payload["max_tokens"] == 8744
    assert fmt.parse_payload("m", "d", repetition_penalty=1.1)["repetition_penalty"] == 1.1


def test_pair_renderer_uses_the_template_file(tmp_path: Path) -> None:
    path = tmp_path / "t.jinja"
    path.write_text(TEMPLATE)
    assert fmt.load_pair_renderer(path)("why [x]", "so") == "query: why [\u200cx]\n\npassage: so"


def test_root_url() -> None:
    assert fmt.root_url("http://h:1/v1") == "http://h:1"
    assert fmt.root_url("http://h:1") == "http://h:1"


# --------------------------------------------------------------------------------------------
# Fake server
# --------------------------------------------------------------------------------------------


def bag_of_words(text: str, dim: int) -> list[float]:
    vector = [0.0] * dim
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % dim] += 1.0
    return vector


def noise(text: str, dim: int) -> list[float]:
    digest = hashlib.sha256(text.encode()).digest()
    return [digest[i % len(digest)] - 127.0 for i in range(dim)]


def overlap(query: str, passage: str) -> float:
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    return float(len(words & set(re.findall(r"[a-z0-9]+", passage.lower()))))


class FakeServer:
    def __init__(self, *, dim: int = 256, degraded: bool = False) -> None:
        self.dim = dim
        self.degraded = degraded
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.finish_reason = "stop"
        self.page_text = "Invoice Total 42.50"

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/version":
            return httpx.Response(200, json={"version": "0.0-test"})
        if path == "/metrics":
            return httpx.Response(200, text="")
        body = json.loads(request.content)
        self.requests.append((path, body))
        embed = noise if self.degraded else bag_of_words
        if path == "/v1/embeddings":
            texts = [re.sub(r"^(query|passage): ", "", t) for t in body["input"]]
            data = [{"index": i, "embedding": embed(t, self.dim)} for i, t in enumerate(texts)]
            return httpx.Response(200, json={"data": data, "usage": {"prompt_tokens": 7}})
        if path == "/v2/embed":
            vectors = [embed(i["content"][0]["text"], self.dim) for i in body["inputs"]]
            return httpx.Response(200, json={"embeddings": {"float": vectors}})
        if path == "/classify":
            if "messages" in body:
                pairs = [tuple(m["content"][0]["text"] for m in body["messages"])]
            else:
                pairs = [tuple(t.split("\n\npassage: ")) for t in body["input"]]
            scores = [overlap(q, p) * (-1 if self.degraded else 1) for q, p in pairs]
            data = [{"index": i, "probs": [s]} for i, s in enumerate(scores)]
            return httpx.Response(200, json={"data": data, "usage": {"prompt_tokens": len(pairs)}})
        if path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": self.page_text},
                            "finish_reason": self.finish_reason,
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        return httpx.Response(404)


def use_server(monkeypatch: pytest.MonkeyPatch, server: FakeServer) -> httpx.Client:
    real_client = httpx.Client

    def make(**_: Any) -> httpx.Client:
        return real_client(transport=httpx.MockTransport(server))

    monkeypatch.setattr(httpx, "Client", make)
    monkeypatch.setattr(identity, "server_identity", lambda *a: {"image_digest": "sha256:abc"})
    monkeypatch.setattr(identity, "gpu_memory_mib", lambda container: 1234)
    monkeypatch.setattr(
        ab, "render_pages", lambda pages, *_: [f"data:{i}" for i in range(len(pages))]
    )
    return make()


def embed_config(**kwargs: Any) -> ab.EmbedConfig:
    defaults: dict[str, Any] = {"n_items": 4, "batch_sizes": [2], "worker_counts": [1]}
    return ab.EmbedConfig("http://fake/v1", "m", "embed", "c", **{**defaults, **kwargs})


def rerank_config(tmp_path: Path, **kwargs: Any) -> ab.RerankConfig:
    template = tmp_path / "template.jinja"
    template.write_text(TEMPLATE)
    defaults: dict[str, Any] = {
        "n_items": 4,
        "concurrencies": [1],
        "batched_sizes": [8],
        "batched_in_flight": [2],
        "chat_template": template,
    }
    return ab.RerankConfig("http://fake/v1", "m", "rerank", "c", **{**defaults, **kwargs})


def parse_config(**kwargs: Any) -> ab.ParseConfig:
    defaults: dict[str, Any] = {"parse_image": "img", "n_pages": 2, "concurrencies": [1, 2]}
    return ab.ParseConfig("http://fake/v1", "m", "parse", "c", **{**defaults, **kwargs})


# --------------------------------------------------------------------------------------------
# Timing and grids
# --------------------------------------------------------------------------------------------


def test_percentile() -> None:
    assert ab.percentile([4.0, 1.0, 3.0, 2.0], 50) == 2.5
    assert ab.percentile([1.0, 2.0], 95) == pytest.approx(1.95)
    assert ab.percentile([7.0], 95) == 7.0


def test_measure_cell_reports_latency_spread_and_excludes_truncated() -> None:
    def send(n: int) -> ab.Sent:
        return ab.Sent(1, tokens=10, truncated=n < 0)

    cell = ab.measure_cell(send, [[1, 2, -1]] * 3, workers=2)
    assert cell["repeats"] == 3
    assert cell["valid_requests"] == 6 and cell["truncated"] == 3
    assert cell["items_per_s_min"] <= cell["items_per_s"] <= cell["items_per_s_max"]
    assert cell["latency_p50_s"] <= cell["latency_p95_s"]


def test_measure_embed_sends_prefixed_passages(monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeServer()
    client = use_server(monkeypatch, server)
    result = ab.measure_embed(client, embed_config(repeats=3))
    cell = result["grid"][0]
    assert cell["repeats"] == 3 and cell["tokens_per_s"] > 0 and cell["latency_p95_s"] >= 0
    for _, body in server.requests:
        assert all(t.startswith("passage: ") for t in body["input"])
        assert body["add_special_tokens"] is False


def test_measure_rerank_checks_and_measures_batched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = FakeServer()
    client = use_server(monkeypatch, server)
    result = ab.measure_rerank(client, rerank_config(tmp_path))
    assert result["batched_vs_single"]["max_abs_diff"] == 0.0
    assert result["batched_grid"][0]["list_size"] == 8
    batched = [body for path, body in server.requests if "input" in body]
    assert batched and all(body["input"][0].startswith("query: ") for body in batched)


def test_measure_rerank_without_template_skips_batched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = use_server(monkeypatch, FakeServer())
    cfg = rerank_config(tmp_path, chat_template=tmp_path / "missing.jinja")
    result = ab.measure_rerank(client, cfg)
    assert "batched_grid" not in result and "run.sh" in result["batched_error"]


def test_batched_pairs_use_the_template_the_server_was_started_with(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "served.jinja").write_text(TEMPLATE)
    client_flags = ["--chat-template", "/templates/old.jinja", "--chat-template"]
    use_server(monkeypatch, FakeServer())
    monkeypatch.setattr(ab, "CHAT_TEMPLATE_DIR", tmp_path)
    monkeypatch.setattr(
        identity,
        "server_identity",
        lambda *a: {"server_flags": [*client_flags, "/templates/served.jinja"]},
    )
    cfg = rerank_config(tmp_path, chat_template=None)
    result = ab.run_benchmark("rerank", cfg, tmp_path)
    assert result["config"]["chat_template"] == tmp_path / "served.jinja"
    assert result["batched_vs_single"]["max_abs_diff"] == 0.0
    assert ab.served_template(["--runner", "pooling"]) is None


def test_measure_parse_never_repeats_a_page(monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeServer()
    client = use_server(monkeypatch, server)
    result = ab.measure_parse(client, parse_config(repeats=3))
    urls = [body["messages"][0]["content"][1]["image_url"]["url"] for _, body in server.requests]
    assert len(urls) == len(set(urls)) == 1 + (2 + 4) * 3
    assert result["truncated_pages"] == 0


def test_measure_parse_counts_truncated_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeServer()
    server.finish_reason = "length"
    client = use_server(monkeypatch, server)
    result = ab.measure_parse(client, parse_config(concurrencies=[1], repeats=1))
    assert result["truncated_pages"] == 2
    assert result["grid"][0]["items_per_s"] == 0
    assert result["grid"][0]["latency_p50_s"] is None


def test_dense_and_labelled_pages() -> None:
    assert ab.dense_pages(3, 1) == ab.dense_pages(3, 1)
    assert len({json.dumps(p) for p in ab.dense_pages(3, 1)}) == 3
    pages = json.loads(quality.PARSE_PAGES_PATH.read_text())["pages"]
    kinds = {block["type"] for page in pages for block in page["blocks"]}
    assert kinds == {"heading", "text", "table", "columns"}
    for page in pages:
        ops, source = ab.layout_page(page)
        drawn = [op[4] for op in ops if op[0] == "text"]
        assert drawn == source.split("\n")
        assert all(0 <= op[1] < 1100 and 0 <= op[2] < 1400 for op in ops)


def test_layout_reads_left_column_first() -> None:
    page = {"blocks": [{"type": "columns", "columns": [["a", "b"], ["c"], ["d"]]}]}
    assert ab.layout_page(page)[1] == "a\nb\nc\nd"
    with pytest.raises(ValueError, match="unknown block"):
        ab.layout_page({"blocks": [{"type": "chart"}]})


# --------------------------------------------------------------------------------------------
# Whole runs: results, references, degraded candidates
# --------------------------------------------------------------------------------------------


def test_run_writes_results_and_reference_in_new_folders(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_server(monkeypatch, FakeServer())
    reference = tmp_path / "not" / "yet" / "there.json"
    out = tmp_path / "results"
    result = ab.run_benchmark("embed", embed_config(), out, save_reference=reference)
    saved = json.loads(reference.read_text())
    assert saved["identity"]["image_digest"] == "sha256:abc"
    assert saved["dataset_sha256"] == quality.file_sha256(quality.RELEVANCE_PATH)
    assert set(result["quality"]) == {"recall@1", "recall@5", "mrr", "ndcg@10"}
    assert result["dataset_sha256"] == saved["dataset_sha256"]
    assert result["input_type_check"]["query_prefix_escaped_min_cosine"] == 1.0
    assert json.loads((out / "embed.json").read_text())["gpu_memory_mib"] == 1234
    assert (out / "aux_results.csv").is_file()


def test_throughput_is_written_before_a_failing_quality_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_server(monkeypatch, FakeServer())

    def boom(*_: Any) -> None:
        raise RuntimeError("server went away")

    monkeypatch.setattr(ab, "embed_quality", boom)
    result = ab.run_benchmark("embed", embed_config(), tmp_path)
    assert "server went away" in result["quality_error"]
    assert json.loads((tmp_path / "embed.json").read_text())["grid"]


def test_bad_reference_fails_before_the_grid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = FakeServer()
    use_server(monkeypatch, server)
    with pytest.raises(FileNotFoundError):
        ab.run_benchmark("embed", embed_config(), tmp_path, compare_reference=tmp_path / "no")
    (tmp_path / "other").write_text(json.dumps({"service": "rerank"}))
    with pytest.raises(ValueError, match="rerank"):
        ab.run_benchmark("embed", embed_config(), tmp_path, compare_reference=tmp_path / "other")
    assert not server.requests


def compare_embed_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, candidate: FakeServer
) -> dict[str, Any]:
    reference = tmp_path / "ref.json"
    use_server(monkeypatch, FakeServer())
    ab.run_benchmark(
        "embed", embed_config(), tmp_path, equivalence_only=True, save_reference=reference
    )
    monkeypatch.undo()
    use_server(monkeypatch, candidate)
    result = ab.run_benchmark(
        "embed", embed_config(), tmp_path, equivalence_only=True, compare_reference=reference
    )
    assert "grid" not in result
    return result


def test_embed_self_comparison(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result = compare_embed_run(monkeypatch, tmp_path, FakeServer())
    assert result["equivalence"]["spearman_mean"] == 1.0
    assert result["equivalence"]["mean_cosine_similarity"] == pytest.approx(1.0, abs=1e-3)


def test_embed_degraded_candidate_scores_lower(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = compare_embed_run(monkeypatch, tmp_path, FakeServer(degraded=True))
    report = result["equivalence"]
    assert result["quality"]["mrr"] < report["reference_metrics"]["mrr"] / 2
    assert report["spearman_mean"] < 0.5
    assert report["topk_overlap_mean"] < 0.5


def test_embed_compares_rankings_across_dimensions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = compare_embed_run(monkeypatch, tmp_path, FakeServer(dim=128))
    report = result["equivalence"]
    assert report["comparable"] is True
    assert report["dimensions"] == {"reference": 256, "candidate": 128}
    assert "mean_cosine_similarity" not in report
    assert report["topk_overlap_mean"] > 0.5


def test_rerank_degraded_candidate_scores_lower(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reference = tmp_path / "ref.json"
    cfg = rerank_config(tmp_path)
    use_server(monkeypatch, FakeServer())
    ab.run_benchmark("rerank", cfg, tmp_path, equivalence_only=True, save_reference=reference)
    monkeypatch.undo()
    use_server(monkeypatch, FakeServer(degraded=True))
    result = ab.run_benchmark(
        "rerank", cfg, tmp_path, equivalence_only=True, compare_reference=reference
    )
    assert result["quality"]["mrr"] < result["equivalence"]["reference_metrics"]["mrr"]
    assert result["equivalence"]["spearman_mean"] < 0


def test_parse_compares_on_reference_images_and_degraded_scores_lower(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reference = tmp_path / "ref.json"
    server = FakeServer()
    server.page_text = "Quarterly Maintenance Report Invoice 2041 Gull Island Ferry Times"
    use_server(monkeypatch, server)
    ab.run_benchmark(
        "parse", parse_config(), tmp_path, equivalence_only=True, save_reference=reference
    )
    monkeypatch.undo()

    candidate = FakeServer()
    candidate.page_text = "?"
    use_server(monkeypatch, candidate)
    monkeypatch.setattr(ab, "render_pages", lambda *a: pytest.fail("must reuse the images"))
    result = ab.run_benchmark(
        "parse", parse_config(), tmp_path, equivalence_only=True, compare_reference=reference
    )
    assert result["quality"]["mean_cer"] > result["equivalence"]["reference_metrics"]["mean_cer"]
    assert result["equivalence"]["mean_text_similarity"] < 0.2
    assert len(result["equivalence"]["similarity_per_page"]) == 12

    changed = parse_config(max_tokens=10)
    result = ab.run_benchmark(
        "parse", changed, tmp_path, equivalence_only=True, compare_reference=reference
    )
    assert result["equivalence"]["comparable"] is False
    assert "max_tokens" in result["equivalence"]["reason"]


def test_penalty_is_part_of_comparability_and_old_references_count_as_1_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reference = tmp_path / "ref.json"
    server = FakeServer()
    use_server(monkeypatch, server)

    def run(cfg: ab.ParseConfig, **kwargs: Path) -> dict[str, Any]:
        return ab.run_benchmark("parse", cfg, tmp_path, equivalence_only=True, **kwargs)

    old_setting = parse_config(repetition_penalty=1.1)
    run(old_setting, save_reference=reference)
    saved = json.loads(reference.read_text())
    assert saved.pop("repetition_penalty") == 1.1
    reference.write_text(json.dumps(saved))  # as saved before the value was recorded

    assert run(old_setting, compare_reference=reference)["equivalence"]["comparable"] is True
    result = run(parse_config(), compare_reference=reference)
    assert result["equivalence"]["comparable"] is False
    assert "repetition_penalty" in result["equivalence"]["reason"]
    assert server.requests[-1][1]["repetition_penalty"] == 1.0
    assert result["quality"]["mean_words_missed"] is not None


def test_draft_counters_and_acceptance() -> None:
    text = (
        "# TYPE vllm:spec_decode_num_draft_tokens_total counter\n"
        'vllm:spec_decode_num_draft_tokens_total{engine="0"} 200.0\n'
        'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 150.0\n'
        'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 9.0\n'
    )
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=text)))
    counters = identity.draft_counters(client, "http://fake/v1")
    assert counters == {"drafted": 200.0, "accepted": 150.0}
    report = identity.draft_acceptance({"drafted": 100.0, "accepted": 100.0}, counters)
    assert report and report["acceptance_rate"] == 0.5
    assert identity.draft_acceptance(counters, counters) is None
    none = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    assert identity.draft_counters(none, "http://fake/v1") is None


# --------------------------------------------------------------------------------------------
# Result files
# --------------------------------------------------------------------------------------------


def test_csv_keeps_older_rows_under_their_columns(tmp_path: Path) -> None:
    (tmp_path / "aux_results.csv").write_text("label,service,best_items_per_s\nold,embed,24.5\n")
    result = {
        "label": "new",
        "service": "rerank",
        "started_at": "t",
        "model": "m",
        "dataset_sha256": "abc",
        "grid": [
            {"items_per_s": 1.0, "latency_p95_s": 9.0},
            {"items_per_s": 3.0, "latency_p95_s": 2.0},
            {"error": "x"},
        ],
        "batched_grid": [{"items_per_s": 4.0, "latency_p95_s": 5.0}],
    }
    ab.append_csv(result, tmp_path)
    with (tmp_path / "aux_results.csv").open() as fh:
        old, new = list(csv.DictReader(fh))
    assert old["label"] == "old" and old["best_items_per_s"] == "24.5"
    assert new["best_items_per_s"] == "4.0" and new["latency_p95_s"] == "5.0"
    assert new["dataset_sha256"] == "abc" and old["dataset_sha256"] == ""


# --------------------------------------------------------------------------------------------
# Run identity
# --------------------------------------------------------------------------------------------


def test_redact_flags() -> None:
    flags = ["model", "--api-key", "s3cret", "--hf-token=abc", "--max-model-len", "10"]
    assert identity.redact_flags(flags) == [
        "model",
        "--api-key",
        "<redacted>",
        "--hf-token=<redacted>",
        "--max-model-len",
        "10",
    ]


def test_load_seconds_reads_docker_timestamps() -> None:
    logs = "2026-01-01T00:01:05.500000000Z INFO:     Application startup complete.\n"
    assert identity.load_seconds("2026-01-01T00:00:00.123456789Z", logs) == 65.4
    assert identity.load_seconds("2026-01-01T00:00:00Z", "still loading") is None


def test_model_revision(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    ref = tmp_path / "hub" / "models--org--name" / "refs"
    ref.mkdir(parents=True)
    (ref / "main").write_text("abc123\n")
    assert identity.model_revision("org/name", [])["revision"] == "abc123"
    assert identity.model_revision("org/name", ["--revision", "def"])["revision"] == "def"
    assert identity.model_revision("org/other", [])["revision"] is None


class Completed:
    def __init__(self, stdout: str, returncode: int = 0) -> None:
        self.stdout = stdout
        self.stderr = ""
        self.returncode = returncode


def fake_docker(cmd: list[str], **_: Any) -> Completed:
    if cmd[1] == "inspect":
        return Completed(
            '"img@sha256:d1"\n["org/name","--max-model-len","8"]\n"2026-01-01T00:00:00Z"'
        )
    if cmd[1] == "logs":
        return Completed("2026-01-01T00:00:30Z Application startup complete.")
    if cmd[1] == "top":
        return Completed("PID\n11\n12\n")
    if cmd[0] == "nvidia-smi":
        return Completed("11, 100\n12, 50\n99, 7000\n")
    return Completed("", returncode=1)


def test_server_identity_and_gpu_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", fake_docker)
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"version": "1.2"}))
    )
    info = identity.server_identity(client, "http://fake/v1", "org/name", "c")
    assert info["image_digest"] == "sha256:d1"
    assert info["vllm_version"] == "1.2"
    assert info["load_seconds"] == 30.0
    assert info["server_flags"] == ["org/name", "--max-model-len", "8"]
    assert "errors" not in info
    assert identity.gpu_memory_mib("c") == 150


def test_identity_failures_are_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Completed("", returncode=1))
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    info = identity.server_identity(client, "http://fake/v1", "m", "gone")
    assert len(info["errors"]) == 2
    assert identity.gpu_memory_mib("gone") is None


# --------------------------------------------------------------------------------------------
# Rendering and CLI
# --------------------------------------------------------------------------------------------


def test_render_pages_sends_specs_on_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], str | None]] = []

    def run(cmd: list[str], **kwargs: Any) -> Completed:
        calls.append((cmd, kwargs.get("input")))
        return Completed("data:image/png;base64,QUJD\n" if cmd[1] == "run" else "")

    monkeypatch.setattr(subprocess, "run", run)
    pages: list[ab.PageOps] = [[["text", 1, 2, 24, "hi"]]]
    assert ab.render_pages(pages, "img", [{"blur": 1.0}]) == ["data:image/png;base64,QUJD"]
    assert "--network" in calls[-1][0]
    assert json.loads(calls[-1][1] or "") == [{"ops": pages[0], "effects": {"blur": 1.0}}]
    with pytest.raises(RuntimeError, match="rendered 1 of 2"):
        ab.render_pages(pages * 2, "img")


def test_ensure_image_present_raises_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Completed("", returncode=1))
    with pytest.raises(RuntimeError, match="not pulled locally"):
        ab.ensure_image_present("some/image:tag")


def test_cli_requires_container_and_parse_image() -> None:
    common = ["--base-url", "http://x/v1", "--model", "m", "--label", "l"]
    for argv in (["embed", *common], ["parse", *common, "--container", "c"]):
        with pytest.raises(SystemExit):
            ab.build_parser().parse_args(argv)


def test_cli_builds_configs() -> None:
    common = ["--base-url", "http://x/v1/", "--model", "m", "--label", "l", "--container", "c"]
    args = ab.build_parser().parse_args(["embed", *common, "--batch-sizes", "1,2"])
    cfg = ab.config_from_args(args)
    assert isinstance(cfg, ab.EmbedConfig)
    assert cfg.base_url == "http://x/v1" and cfg.batch_sizes == [1, 2] and cfg.repeats == 3
    args = ab.build_parser().parse_args(
        ["parse", *common, "--parse-image", "i", "--repetition-penalty", "1.05"]
    )
    parse = ab.config_from_args(args)
    assert isinstance(parse, ab.ParseConfig)
    assert parse.max_tokens == 8744 and parse.concurrencies == [1, 4, 8, 16, 32]
    assert parse.repetition_penalty == 1.05
    assert isinstance(
        ab.config_from_args(ab.build_parser().parse_args(["rerank", *common])), ab.RerankConfig
    )


def test_main_reports_quality_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(ab, "run_benchmark", lambda *a, **k: {"quality_error": "x"})
    common = ["--base-url", "http://x/v1", "--model", "m", "--label", "l", "--container", "c"]
    assert ab.main(["rerank", *common, "--out", str(tmp_path)]) == 1
