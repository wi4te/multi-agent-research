"""Evaluation harness for the multi-agent research assistant.

Measures two things, per the labeled dataset in evaluation/dataset.py:

1. Retrieval hit@5 — for knowledge-base questions, does the expected
   document appear in the top-5 pgvector results?
2. Tool-choice accuracy — does the Researcher's LLM-driven tool loop
   call the tools the question requires?

Modes:
    python -m evaluation.run_eval           # structural (MOCK_MODE): plumbing only
    python -m evaluation.run_eval --full    # real metrics (needs DB + AWS + MOCK_MODE=false)

Structural mode verifies the dataset and the instrumented tool loop
end-to-end without network or database access, and writes a report whose
metrics are explicitly marked N/A. Real numbers are only produced in
--full mode; do not quote structural-mode output as performance.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

from evaluation.dataset import (
    DOCUMENTS, QUESTIONS, EVAL_SOURCE_PREFIX, validate,
    VECTOR_TOOL, WEB_TOOL,
)

REPORT_PATH = os.path.join(os.path.dirname(__file__), "report.md")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "results.json")


def _tool_names_to_q(expected):
    return "+".join(t.replace("_tool", "") for t in expected)


def run_retrieval_eval():
    """Hit@5 over knowledge-base questions. Requires DB + real embeddings."""
    from tools.vector_search import search_similar
    doc_source = {d["id"]: d["source"] for d in DOCUMENTS}
    hits, total = 0, 0
    rows = []
    for q in QUESTIONS:
        if q["expected_doc"] is None:
            continue
        total += 1
        results = search_similar(q["question"], k=5)
        got_sources = [r.get("source") for r in results]
        hit = doc_source[q["expected_doc"]] in got_sources
        hits += int(hit)
        rows.append({"id": q["id"], "hit": hit, "retrieved_sources": got_sources})
    return {
        "metric": "retrieval_hit_at_5",
        "hits": hits,
        "total": total,
        "accuracy": hits / total if total else 0.0,
        "rows": rows,
    }


def run_tool_choice_eval():
    """Tool-choice accuracy: expected tools must be a subset of called tools."""
    import agents.researcher as researcher
    from monitoring.usage import accumulate_usage

    original_execute = researcher._execute_tool
    records = []

    def recording_execute(call):
        records.append(call["name"])
        return original_execute(call)

    researcher._execute_tool = recording_execute
    try:
        correct, total = 0, 0
        usage = {"input_tokens": 0, "output_tokens": 0}
        rows = []
        for q in QUESTIONS:
            records.clear()
            t0 = time.perf_counter()
            state = {
                "question": q["question"], "plan": [],
                "usage": {"input_tokens": 0, "output_tokens": 0},
            }
            try:
                result = researcher.researcher_node(state)
                usage = accumulate_usage(usage, result.get("usage", {}))
                called = set(records)
                expected = set(q["expected_tools"])
                ok = expected <= called
                correct += int(ok)
                total += 1
                rows.append({
                    "id": q["id"], "expected": sorted(expected),
                    "called": sorted(called), "correct": ok,
                    "latency_ms": round((time.perf_counter() - t0) * 1000),
                })
            except Exception as e:  # noqa: BLE001 - record and continue
                rows.append({"id": q["id"], "error": str(e)[:200]})
        return {
            "metric": "tool_choice_accuracy",
            "correct": correct,
            "total": total,
            "accuracy": correct / total if total else 0.0,
            "usage": usage,
            "rows": rows,
        }
    finally:
        researcher._execute_tool = original_execute


def run_full():
    """Full evaluation: ingest eval docs, then run both evals."""
    from tools.vector_search import chunk_text, add_document_chunks
    from database.connection import SessionLocal, init_db
    from sqlalchemy import text as sql_text

    init_db()
    db = SessionLocal()
    try:
        db.execute(sql_text("DELETE FROM documents WHERE source LIKE :p"),
                   {"p": EVAL_SOURCE_PREFIX + "%"})
        db.commit()
    finally:
        db.close()

    chunks_stored = 0
    for d in DOCUMENTS:
        chunks = chunk_text(d["content"])
        chunks_stored += add_document_chunks(chunks, d["source"])

    retrieval = run_retrieval_eval()
    tool_choice = run_tool_choice_eval()
    return {"chunks_stored": chunks_stored, "retrieval": retrieval, "tool_choice": tool_choice}


def run_structural():
    """Plumbing check: dataset valid, tool loop executes, nothing external."""
    dataset_errors = validate()

    # Run the instrumented tool loop in MOCK_MODE (mock LLM calls both tools,
    # mock tools touch no DB/network) to prove the harness wiring works.
    import agents.researcher as researcher
    records = []
    original = researcher._execute_tool

    def recording(call):
        records.append(call["name"])
        return original(call)

    researcher._execute_tool = recording
    try:
        sample = QUESTIONS[0]
        state = {"question": sample["question"], "plan": [],
                 "usage": {"input_tokens": 0, "output_tokens": 0}}
        researcher.researcher_node(state)
        loop_ok = VECTOR_TOOL in records and WEB_TOOL in records
    except Exception as e:  # noqa: BLE001
        loop_ok = False
        dataset_errors.append(f"tool loop failed: {e}")
    finally:
        researcher._execute_tool = original

    return {
        "dataset_valid": not dataset_errors,
        "dataset_errors": dataset_errors,
        "questions": len(QUESTIONS),
        "documents": len(DOCUMENTS),
        "tool_loop_verified": loop_ok,
    }


def write_report(mode, results, started_at):
    if mode == "full":
        r, t = results["retrieval"], results["tool_choice"]
        lines = [
            "# Evaluation Report",
            "",
            f"Mode: **full** (real models + DB) — run {started_at}",
            "",
            "## Metrics",
            "",
            f"- **Retrieval hit@5**: {r['hits']}/{r['total']} = {r['accuracy']:.1%}",
            f"- **Tool-choice accuracy**: {t['correct']}/{t['total']} = {t['accuracy']:.1%}",
            f"- **LLM tokens (eval run)**: input={t['usage']['input_tokens']}, "
            f"output={t['usage']['output_tokens']}",
            f"- **Eval documents ingested**: {len(DOCUMENTS)} docs, "
            f"{results['chunks_stored']} chunks",
            "",
            "## Per-question detail",
            "",
            "| id | retrieval hit | tools expected | tools called | tool ok | latency ms |",
            "|----|---------------|----------------|--------------|---------|------------|",
        ]
        tool_rows = {row["id"]: row for row in t["rows"] if "id" in row}
        for row in r["rows"]:
            q = next(x for x in QUESTIONS if x["id"] == row["id"])
            tr = tool_rows.get(row["id"], {})
            expected = _tool_names_to_q(q["expected_tools"])
            called = _tool_names_to_q(tr.get("called", []))
            lines.append(
                f"| {row['id']} | {'Y' if row['hit'] else 'N'} | {expected} "
                f"| {called} | {'Y' if tr.get('correct') else 'N'} "
                f"| {tr.get('latency_ms', '-')} |"
            )
        for q in QUESTIONS:
            if q["expected_doc"] is None:
                tr = tool_rows.get(q["id"], {})
                lines.append(
                    f"| {q['id']} | n/a (web) | {_tool_names_to_q(q['expected_tools'])} "
                    f"| {_tool_names_to_q(tr.get('called', []))} "
                    f"| {'Y' if tr.get('correct') else 'N'} | {tr.get('latency_ms', '-')} |"
                )
        report = "\n".join(lines) + "\n"
    else:
        report = (
            "# Evaluation Report\n"
            "\n"
            f"Mode: **structural** (MOCK_MODE) — run {started_at}\n"
            "\n"
            "This mode validates the dataset and harness plumbing only.\n"
            "Metrics below are **not** performance numbers.\n"
            "\n"
            f"- Dataset valid: {results['dataset_valid']}\n"
            f"- Dataset errors: {results['dataset_errors'] or 'none'}\n"
            f"- Questions: {results['questions']}, documents: {results['documents']}\n"
            f"- Tool loop wiring verified: {results['tool_loop_verified']}\n"
            "\n"
            "Run `python -m evaluation.run_eval --full` with MOCK_MODE=false,\n"
            "a live database, and valid AWS credentials for real metrics.\n"
        )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"mode": mode, "generated_at": started_at, "results": results},
                  f, indent=2, default=str)
    return REPORT_PATH


def main():
    mode = "full" if "--full" in sys.argv else "structural"
    if mode == "full" and os.getenv("MOCK_MODE", "false").lower() == "true":
        print("ERROR: --full requires MOCK_MODE=false (got MOCK_MODE=true). "
              "Set MOCK_MODE=false with valid AWS credentials and a live database.")
        sys.exit(2)

    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"Running evaluation in {mode} mode...")
    t0 = time.perf_counter()
    results = run_full() if mode == "full" else run_structural()
    report = write_report(mode, results, started_at)

    print(f"Done in {time.perf_counter() - t0:.1f}s")
    if mode == "full":
        r, t = results["retrieval"], results["tool_choice"]
        print(f"  retrieval_hit_at_5: {r['hits']}/{r['total']} = {r['accuracy']:.1%}")
        print(f"  tool_choice_accuracy: {t['correct']}/{t['total']} = {t['accuracy']:.1%}")
    else:
        print(f"  dataset_valid: {results['dataset_valid']}")
        print(f"  tool_loop_verified: {results['tool_loop_verified']}")
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
