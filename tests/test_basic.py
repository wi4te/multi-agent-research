"""Basic tests for the multi-agent research assistant."""
import os
import sys
import pytest

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_imports():
    """Test that core modules can be imported."""
    try:
        from agents.planner import planner_node
        from agents.researcher import researcher_node
        from agents.writer import writer_node
        from agents.critic import critic_node
        assert True
    except ImportError as e:
        pytest.fail(f"Failed to import agent modules: {e}")


def test_vector_search_mock():
    """Test mock embedding generation."""
    from tools.vector_search import _mock_embedding
    embedding = _mock_embedding("test text")
    assert isinstance(embedding, list)
    assert len(embedding) == 1536  # Must match Bedrock Titan dimensions
    assert all(isinstance(x, float) for x in embedding)


def test_mock_embedding_deterministic():
    """Same text should produce same embedding."""
    from tools.vector_search import _mock_embedding
    emb1 = _mock_embedding("hello world")
    emb2 = _mock_embedding("hello world")
    assert emb1 == emb2


def test_mock_embedding_different_texts():
    """Different texts should produce different embeddings."""
    from tools.vector_search import _mock_embedding
    emb1 = _mock_embedding("hello")
    emb2 = _mock_embedding("world")
    assert emb1 != emb2


def test_planner_node_mock():
    """Test planner generates a plan in mock mode."""
    os.environ["MOCK_MODE"] = "true"
    from agents.planner import planner_node
    state = {"question": "What is AI?"}
    result = planner_node(state)
    assert "plan" in result
    assert isinstance(result["plan"], list)
    assert len(result["plan"]) > 0


def test_critic_node_mock():
    """Test critic reviews an answer in mock mode."""
    os.environ["MOCK_MODE"] = "true"
    from agents.critic import critic_node
    state = {
        "question": "What is AI?",
        "draft_answer": "AI is artificial intelligence."
    }
    result = critic_node(state)
    assert "final_answer" in result


def test_chunk_text_short():
    """Short text should be a single chunk."""
    from tools.vector_search import chunk_text
    assert chunk_text("hello world") == ["hello world"]


def test_chunk_text_empty():
    """Empty or whitespace-only text should produce no chunks."""
    from tools.vector_search import chunk_text
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_chunk_text_long_respects_size():
    """Long text must split into chunks within chunk_size, with overlap."""
    from tools.vector_search import chunk_text
    text = " ".join(["word"] * 500)  # ~2500 chars
    chunks = chunk_text(text, chunk_size=1000, chunk_overlap=200)
    assert len(chunks) > 1
    assert all(len(c) <= 1000 for c in chunks)
    # Consecutive chunks must share words (overlap preserved).
    assert set(chunks[0].split()) & set(chunks[1].split())


def test_chunk_text_invalid_overlap():
    """Overlap >= chunk_size must be rejected."""
    import pytest
    from tools.vector_search import chunk_text
    with pytest.raises(ValueError):
        chunk_text("x " * 100, chunk_size=100, chunk_overlap=100)


def test_web_search_mock(monkeypatch):
    """MOCK_MODE=true must return placeholder results without network."""
    monkeypatch.setenv("MOCK_MODE", "true")
    from tools.web_search import web_search
    results = web_search("test query", max_results=2)
    assert isinstance(results, list)
    assert len(results) == 2
    assert all(set(r.keys()) == {"title", "url", "snippet"} for r in results)


def test_extract_usage_no_metadata():
    """Responses without usage_metadata return zeros."""
    from monitoring.usage import extract_usage
    assert extract_usage(None) == {"input_tokens": 0, "output_tokens": 0}


def test_extract_usage_with_metadata():
    """usage_metadata on a response must be read correctly."""
    from monitoring.usage import extract_usage

    class FakeResponse:
        usage_metadata = {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30}

    assert extract_usage(FakeResponse()) == {"input_tokens": 10, "output_tokens": 20}


def test_accumulate_usage_and_cost():
    """Usage sums across calls and cost uses the documented prices."""
    from monitoring.usage import accumulate_usage, estimate_cost_usd
    total = accumulate_usage(
        {"input_tokens": 5, "output_tokens": 5},
        {"input_tokens": 10, "output_tokens": 15},
    )
    assert total == {"input_tokens": 15, "output_tokens": 20}
    # $3/M input + $15/M output -> (15*0.003 + 20*0.015)/1000
    assert abs(estimate_cost_usd(total) - 0.000345) < 1e-9


def test_researcher_tools_mock(monkeypatch):
    """Retrieval tools return text results without DB or network in mock mode."""
    monkeypatch.setenv("MOCK_MODE", "true")
    from agents.researcher import vector_search_tool, web_search_tool
    v = vector_search_tool.invoke({"query": "test"})
    w = web_search_tool.invoke({"query": "test"})
    assert isinstance(v, str) and v
    assert isinstance(w, str) and w


def test_researcher_node_mock_tool_loop(monkeypatch):
    """MOCK_MODE researcher must run the tool loop and accumulate usage."""
    monkeypatch.setenv("MOCK_MODE", "true")
    from agents.researcher import researcher_node
    state = {
        "question": "What is RAG?",
        "plan": ["Define RAG"],
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }
    result = researcher_node(state)
    # Mock LLM: first call emits tool calls, second returns this exact synthesis.
    assert result["research_findings"] == "Mock research findings synthesized from tool results."
    # Usage accumulated across both LLM calls of the loop.
    assert result["usage"]["input_tokens"] > 0
    assert result["usage"]["output_tokens"] > 0
