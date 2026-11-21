"""Tests for the evaluation harness (no DB, no network, no AWS)."""
import os

os.environ.setdefault("MOCK_MODE", "true")


def test_dataset_valid():
    """Dataset must pass its own integrity checks."""
    from evaluation.dataset import validate
    errors = validate()
    assert errors == [], f"dataset errors: {errors}"


def test_dataset_size():
    """Dataset must have the agreed minimums for meaningful metrics."""
    from evaluation.dataset import DOCUMENTS, QUESTIONS
    assert len(DOCUMENTS) >= 10
    assert len(QUESTIONS) >= 15
    # Every tool-relevant label must be one the Researcher can actually call.
    from agents.researcher import TOOL_MAP
    for q in QUESTIONS:
        assert set(q["expected_tools"]) <= set(TOOL_MAP)


def test_eval_docs_chunk_nonempty():
    """Every eval document must produce at least one chunk."""
    from tools.vector_search import chunk_text
    from evaluation.dataset import DOCUMENTS
    for d in DOCUMENTS:
        assert chunk_text(d["content"]) != [], d["id"]


def test_structural_eval_end_to_end(monkeypatch, tmp_path):
    """Structural mode must run fully offline and write a report."""
    monkeypatch.setenv("MOCK_MODE", "true")
    import evaluation.run_eval as run_eval
    monkeypatch.setattr(run_eval, "REPORT_PATH", str(tmp_path / "report.md"))
    monkeypatch.setattr(run_eval, "RESULTS_PATH", str(tmp_path / "results.json"))

    results = run_eval.run_structural()
    assert results["dataset_valid"] is True
    assert results["tool_loop_verified"] is True

    path = run_eval.write_report("structural", results, "test-time")
    content = open(path, encoding="utf-8").read()
    assert "not" in content.lower() or "N/A" in content or "MOCK_MODE" in content
    assert "performance numbers" in content  # structural must disclaim metrics
