"""Researcher agent: LLM-driven tool use over vector search and web search.

The Researcher binds retrieval tools to the LLM (function calling) and runs
a bounded tool loop: Claude decides when to query the knowledge base or the
web, executes the calls, and synthesizes findings from the results.
"""
import os
import logging
from dotenv import load_dotenv
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from monitoring.usage import extract_usage, accumulate_usage

load_dotenv()
logger = logging.getLogger(__name__)

MAX_TOOL_STEPS = 3  # maximum tool-calling rounds per research run


def _is_mock() -> bool:
    """Read MOCK_MODE at call time so tests can toggle it."""
    return os.getenv("MOCK_MODE", "false").lower() == "true"


@tool
def vector_search_tool(query: str) -> str:
    """Search the internal knowledge base for document chunks relevant to the query."""
    if _is_mock():
        return f"[mock] No knowledge-base hits for: {query}"
    from tools.vector_search import search_similar
    results = search_similar(query, k=5)
    if not results:
        return "No matching documents in the knowledge base."
    return "\n".join(f"- [{r['source']}] {r['content'][:300]}" for r in results)


@tool
def web_search_tool(query: str) -> str:
    """Search the public web for current information about the query."""
    from tools.web_search import web_search as _web_search
    results = _web_search(query, max_results=3)
    if not results:
        return "No web results found."
    return "\n".join(f"- {r['title']} ({r['url']}): {r['snippet']}" for r in results)


TOOLS = [vector_search_tool, web_search_tool]
TOOL_MAP = {t.name: t for t in TOOLS}


class _MockToolLLM:
    """Deterministic stand-in for ChatBedrock in MOCK_MODE.

    First invocation emits tool calls; any invocation following tool
    results returns a final synthesized answer. Exercises the real tool
    loop without network or database access.
    """

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(
                content="Mock research findings synthesized from tool results.",
                usage_metadata={"input_tokens": 40, "output_tokens": 60, "total_tokens": 100},
            )
        return AIMessage(
            content="",
            usage_metadata={"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
            tool_calls=[
                {"name": "vector_search_tool", "args": {"query": "mock"}, "id": "call_1"},
                {"name": "web_search_tool", "args": {"query": "mock"}, "id": "call_2"},
            ],
        )


def get_llm():
    """ChatBedrock with tool-binding support, or the deterministic mock."""
    if _is_mock():
        return _MockToolLLM()
    from langchain_aws import ChatBedrock
    return ChatBedrock(
        model_id=os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20241022-v2:0"),
        region_name=os.getenv("AWS_REGION", "us-east-1"),
        model_kwargs={"temperature": 0.3, "max_tokens": 2048}
    )


def _execute_tool(call: dict) -> str:
    """Run one tool call, converting failures into tool-result text."""
    tool_impl = TOOL_MAP.get(call["name"])
    if tool_impl is None:
        return f"Error: unknown tool '{call['name']}'"
    try:
        return str(tool_impl.invoke(call["args"]))
    except Exception as e:
        logger.warning(f"Tool {call['name']} failed: {e}")
        return f"Error: tool execution failed: {e}"


def researcher_node(state: dict) -> dict:
    """Researcher agent: bounded LLM-driven tool loop over retrieval tools."""
    usage = state.get("usage", {})
    llm = get_llm().bind_tools(TOOLS)

    messages = [
        SystemMessage(
            "You are a research agent. Use vector_search_tool to query the "
            "internal knowledge base and web_search_tool for current public "
            "information. Gather what you need, then synthesize factual "
            "research findings."
        ),
        HumanMessage(
            content=f"Question: {state['question']}\n"
            f"Plan: {state.get('plan', [])}\n\n"
            "Research this now using the tools, then summarize your findings."
        ),
    ]

    for _ in range(MAX_TOOL_STEPS):
        response = llm.invoke(messages)
        usage = accumulate_usage(usage, extract_usage(response))

        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            return {"research_findings": response.content or "", "usage": usage}

        messages.append(response)
        for call in tool_calls:
            messages.append(ToolMessage(content=_execute_tool(call), tool_call_id=call["id"]))

    # Tool-step cap reached: force a final synthesis without tools.
    response = get_llm().invoke(messages)
    usage = accumulate_usage(usage, extract_usage(response))
    return {"research_findings": response.content or "", "usage": usage}
