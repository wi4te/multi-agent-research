"""Web search tool: DuckDuckGo (keyless) in production, mock in MOCK_MODE."""
import os
import logging
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


def _is_mock() -> bool:
    """Read MOCK_MODE at call time so tests can toggle it."""
    return os.getenv("MOCK_MODE", "false").lower() == "true"


def _mock_search(query: str, max_results: int) -> List[Dict[str, str]]:
    """Placeholder results for testing without network access."""
    return [
        {
            "title": f"Result {i + 1} for: {query}",
            "url": "https://example.com",
            "snippet": f"Mock search result for query: {query}. "
                       f"Set MOCK_MODE=false for real DuckDuckGo results.",
        }
        for i in range(max_results)
    ]


def web_search(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Search the web via DuckDuckGo; returns list of {title, url, snippet}."""
    if _is_mock():
        return _mock_search(query, max_results)

    try:
        from ddgs import DDGS
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                })
        return results
    except Exception as e:
        # Network/tool failures degrade to "no results" instead of a 500.
        logger.warning(f"Web search failed, continuing without it: {e}")
        return []
