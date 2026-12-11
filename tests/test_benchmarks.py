"""Exercise known metric regressions and all modes without requiring external servers."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rag_eval import ollama
from rag_eval.benchmarks import (
    Workspace,
    bounded_context,
    evaluate_vector_databases,
    vector_workload,
)
from rag_eval.cli import run
from rag_eval.config import BackendSettings, load_settings
from rag_eval.corpus import Chunk, CorpusReader, csv_as_text, load_cases
from rag_eval.metrics import neighbor_recall, retrieval_metrics

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo.toml"


def test_duplicate_source_is_not_credit_twice() -> None:
    """Fix the legacy recall overflow and distinguish a hit from finding all sources."""
    metrics = retrieval_metrics(["a", "b"], ["a", "a", "other"], 3)
    assert metrics["hit_at_k"] == 1
    assert metrics["precision_at_k"] == pytest.approx(1 / 3)
    assert metrics["recall_at_k"] == pytest.approx(0.5)
    assert metrics["average_precision_at_k"] == pytest.approx(0.5)
    assert metrics["ndcg_at_k"] < 1.0
    assert neighbor_recall([1, 2, 3], [2, 2]) == pytest.approx(1 / 3)


def test_legacy_cases_and_ambiguous_paths(tmp_path: Path) -> None:
    """Read both legacy label keys and require a full path to resolve colliding names."""
    chunks = [Chunk("one/file.pdf", 1, "First"), Chunk("two/file.pdf", 1, "Second")]
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([{"question": "What?", "expected_doc": ["file.pdf"]}]))
    with pytest.raises(ValueError, match="ambiguous"):
        load_cases(path, chunks)
    path.write_text(
        json.dumps(
            [
                {"question": "What?", "relevant_doc": "one\\file.pdf"},
                {"question": "Which?", "expected_doc": ["two/file.pdf"]},
                {"question": "Unlabeled?", "relevant_doc": [""]},
            ]
        )
    )
    assert [case.sources for case in load_cases(path, chunks)] == [
        ("one/file.pdf",),
        ("two/file.pdf",),
        (),
    ]


def test_loader_and_holdout_are_deterministic() -> None:
    """Ensure the shared corpus reader is stable and the holdout excludes queried documents."""
    settings = load_settings(DEMO)
    settings = replace(settings, vector_db=replace(settings.vector_db, workload="holdout"))
    chunks = CorpusReader(settings.data).load()
    workspace = Workspace(settings, chunks, [], set())
    indexed, _, cases, queries, _, _ = vector_workload(workspace)
    _, _, repeated_cases, repeated_queries, _, _ = vector_workload(workspace)
    assert {chunk.source for chunk in indexed}.isdisjoint(
        case.id.split("#chunk=")[0] for case in cases
    )
    assert cases == repeated_cases
    np.testing.assert_equal(queries, repeated_queries)
    assert (
        csv_as_text('name;value\n"Alpha; Beta";34\nGamma;99', 1) == "name: Alpha; Beta | value: 34"
    )


def test_context_reports_only_sent_passages() -> None:
    """Keep the evidence budget strict and only list passages with text included."""
    chunks = [Chunk("a.txt", 1, "alpha " * 12), Chunk("b.txt", 1, "bravo")]
    text, sent = bounded_context(chunks, 30)
    assert len(text) == 30
    assert sent == chunks[:1]


def test_all_cli_with_stub_ollama(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify shared cases, actual judge questions, timing options, and exported artifacts."""
    pytest.importorskip("rouge_score")
    pytest.importorskip("sacrebleu")
    settings_text = DEMO.read_text(encoding="utf-8")
    demo_path = (DEMO.parent / "demo").as_posix()
    settings_text = settings_text.replace('"demo/', f'"{demo_path}/')
    config = tmp_path / "all.toml"
    config.write_text(
        settings_text + '\n[llm]\nmodels = ["candidate"]\njudge = "judge"\n', encoding="utf-8"
    )
    calls = []

    def fake_open(request: object, timeout: float) -> io.BytesIO:
        """Return deterministic API responses and retain submitted fields for assertions."""
        body = json.loads(request.data)
        calls.append(body)
        if body["model"] == "judge":
            response = json.dumps(dict.fromkeys(ollama.CRITERIA, 8))
        else:
            response = "<think>excluded</think>Test response."
        return io.BytesIO(
            json.dumps({"done": True, "response": response, "eval_count": 2}).encode()
        )

    monkeypatch.setattr(ollama, "urlopen", fake_open)
    result = run("all", config, tmp_path / "out")
    manifest = json.loads((result / "run.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["completed"] == ["embeddings", "vector-db", "llm"]
    for mode in manifest["completed"]:
        assert {path.name for path in (result / mode).iterdir()} == {
            "details.csv",
            "summary.csv",
            "summary.json",
        }
    assert len(calls) == 6
    assert calls[0]["options"]["num_predict"] == 512
    assert json.loads(calls[1]["prompt"])["question"] == "How long do entries remain in the cache?"
    assert calls[1]["format"]["required"] == list(ollama.CRITERIA)
    with (result / "llm" / "details.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["answer"] == "Test response."
    assert float(rows[0]["faithfulness"]) == 0.8
    assert "context" not in rows[0]


def test_qdrant_local_adapter() -> None:
    """Check ingestion, cosine retrieval, and cleanup against the real in-memory SDK."""
    pytest.importorskip("qdrant_client")
    from rag_eval.backends import open_backend

    data = np.asarray([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    handle = open_backend(BackendSettings("qdrant", "qdrant-local", url=":memory:"), data, 2)
    try:
        assert handle.algorithm == "flat-local"
        assert handle.search(data[0], 2) == [0, 1]
    finally:
        handle.close()

    settings = load_settings(DEMO)
    settings = replace(
        settings, backends=[BackendSettings("qdrant", "qdrant-local", url=":memory:")]
    )
    chunks = CorpusReader(settings.data).load()
    assert settings.data.queries is not None
    cases = load_cases(settings.data.queries, chunks)
    details, summary = evaluate_vector_databases(Workspace(settings, chunks, cases, set()))
    assert [row["backend"] for row in summary] == ["exact-baseline", "qdrant-local"]
    assert len(details) == 2 * len(cases) * settings.vector_db.repetitions
    assert summary[1]["neighbor_recall_at_k"] == 1.0
