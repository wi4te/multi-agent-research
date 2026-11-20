"""Token usage, latency, and estimated cost tracking.

Pricing defaults follow AWS Bedrock list prices for Claude 3.5 Sonnet
(USD $3/M input, $15/M output tokens). Override via environment variables
if you change models.
"""
import os
import logging
from typing import Dict

logger = logging.getLogger(__name__)

INPUT_PRICE_PER_1K = float(os.getenv("LLM_INPUT_PRICE_PER_1K", "0.003"))
OUTPUT_PRICE_PER_1K = float(os.getenv("LLM_OUTPUT_PRICE_PER_1K", "0.015"))


def extract_usage(response) -> Dict[str, int]:
    """Safely pull token counts from a LangChain AIMessage."""
    meta = getattr(response, "usage_metadata", None)
    if isinstance(meta, dict):
        return {
            "input_tokens": int(meta.get("input_tokens", 0)),
            "output_tokens": int(meta.get("output_tokens", 0)),
        }
    return {"input_tokens": 0, "output_tokens": 0}


def accumulate_usage(current: Dict[str, int], new: Dict[str, int]) -> Dict[str, int]:
    """Sum two usage dicts (missing keys treated as 0)."""
    return {
        "input_tokens": current.get("input_tokens", 0) + new.get("input_tokens", 0),
        "output_tokens": current.get("output_tokens", 0) + new.get("output_tokens", 0),
    }


def estimate_cost_usd(usage: Dict[str, int]) -> float:
    """Estimated LLM cost in USD (input + output tokens at list price)."""
    return (
        usage.get("input_tokens", 0) / 1000 * INPUT_PRICE_PER_1K
        + usage.get("output_tokens", 0) / 1000 * OUTPUT_PRICE_PER_1K
    )


def log_request(question: str, usage: Dict[str, int], latency_ms: float) -> None:
    """Log one completed research request with tokens, latency, and cost."""
    logger.info(
        "research_request question=%r latency_ms=%.0f input_tokens=%d output_tokens=%d est_cost_usd=%.5f",
        question[:80],
        latency_ms,
        usage.get("input_tokens", 0),
        usage.get("output_tokens", 0),
        estimate_cost_usd(usage),
    )
