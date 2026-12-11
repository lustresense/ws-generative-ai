"""LangGraph ReAct agent using Anthropic SDK via 9Router and MemorySaver."""

from __future__ import annotations

import operator
import os
from pathlib import Path
from typing import Annotated, Optional, TypedDict

import anthropic
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from backend.tools import TOOL_FUNCTIONS, TOOL_SCHEMAS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT.parent / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

DEFAULT_ANTHROPIC_MODEL = "nvidia/nvidia/nemotron-3-ultra-550b-a55b"
DEFAULT_NINEROUTER_URL = "https://9router.momominum.tech/v1"
MAX_ITERATIONS = 15

SYSTEM_PROMPT = """You are an autonomous AI agent with access to tools:
calculator, python_repl, web_search, get_datetime, and save_note.

Use tools whenever they will improve accuracy:
- calculator: for any math
- python_repl: for complex data processing or code execution
- web_search: for current events or facts you are uncertain about (note: MOCK search)
- get_datetime: when the current date or time is needed
- save_note: to record important findings mid-task

Think step by step. Always verify numerical results with the calculator.
When done, give a clear, complete final answer."""


def get_anthropic_base_url() -> str:
    """Return 9Router base URL without trailing /v1 for the Anthropic SDK."""
    raw = os.environ.get("NINEROUTER_BASE_URL", DEFAULT_NINEROUTER_URL).rstrip("/")
    if raw.endswith("/v1"):
        return raw[:-3]
    return raw


def get_default_model() -> str:
    """Return the configured Anthropic-compatible model name."""
    return os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)


def get_anthropic_client() -> anthropic.Anthropic:
    """Create an Anthropic SDK client configured for 9Router."""
    return anthropic.Anthropic(
        api_key=os.environ["NINEROUTER_API_KEY"],
        base_url=get_anthropic_base_url(),
    )


class AgentState(TypedDict):
    """LangGraph state for the ReAct loop."""

    messages: Annotated[list, operator.add]
    iteration: int
    session_id: str


def make_agent(
    model: Optional[str] = None,
    client: Optional[anthropic.Anthropic] = None,
    checkpointer: Optional[MemorySaver] = None,
    max_iterations: int = MAX_ITERATIONS,
) -> tuple:
    """Build and compile the LangGraph ReAct agent. Returns (app, checkpointer)."""
    active_model = model or get_default_model()
    active_client = client or get_anthropic_client()
    active_checkpointer = checkpointer or MemorySaver()

    def llm_node(state: AgentState) -> dict:
        """Call Anthropic-compatible model with tool definitions."""
        response = active_client.messages.create(
            model=active_model,
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=[
                {"role": m["role"], "content": m["content"]}
                for m in state["messages"]
            ],
        )

        content_blocks: list[dict] = []
        for block in response.content:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                text_val = getattr(block, "text", "")
                if text_val:
                    content_blocks.append({"type": "text", "text": text_val})
            elif block_type == "tool_use":
                content_blocks.append(
                    {
                        "type": "tool_use",
                        "id": getattr(block, "id"),
                        "name": getattr(block, "name"),
                        "input": getattr(block, "input") or {},
                    }
                )
            # ThinkingBlock and other non-text/tool blocks are intentionally skipped

        if not content_blocks:
            content_blocks.append({"type": "text", "text": "No response text produced."})

        return {
            "messages": [{"role": "assistant", "content": content_blocks}],
            "iteration": state["iteration"] + 1,
        }

    def tool_node(state: AgentState) -> dict:
        """Execute all tool calls requested by the LLM."""
        last_msg = state["messages"][-1]
        content = last_msg.get("content", [])
        tool_results: list[dict] = []

        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                fn_name = block["name"]
                fn_args = dict(block.get("input") or {})

                if fn_name == "save_note":
                    fn_args["session_id"] = state.get("session_id", "default")

                fn = TOOL_FUNCTIONS.get(fn_name)
                if fn is None:
                    result = f"Unknown tool: {fn_name}"
                else:
                    try:
                        result = fn(**fn_args)
                    except Exception as exc:
                        result = f"Error executing {fn_name}: {exc}"

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block["id"],
                        "content": str(result),
                    }
                )

        return {"messages": [{"role": "user", "content": tool_results}]}

    def route(state: AgentState) -> str:
        """Route to tools if tool_use blocks exist and iteration < max_iterations."""
        if state["iteration"] >= max_iterations:
            return END
        last = state["messages"][-1]
        content = last.get("content", [])
        if isinstance(content, list):
            has_tools = any(
                isinstance(b, dict) and b.get("type") == "tool_use"
                for b in content
            )
            return "tools" if has_tools else END
        return END

    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")

    app = graph.compile(checkpointer=active_checkpointer)
    return app, active_checkpointer


def _current_turn_slice(messages: list[dict]) -> list[dict]:
    """Slice messages starting from the latest plain-text user prompt."""
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            return messages[i:]
    return messages


def extract_final_answer(messages: list[dict]) -> str:
    """Extract the last assistant text response as the final answer."""
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content", [])
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [
                b["text"]
                for b in content
                if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
            ]
            if texts:
                return "\n".join(texts)
    return "No final answer produced."


def extract_tool_calls(
    messages: list[dict],
    current_turn_only: bool = False,
) -> list[dict]:
    """Extract tool call records for API responses and UI rendering."""
    target = _current_turn_slice(messages) if current_turn_only else messages
    calls: list[dict] = []
    for msg in target:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content") or []
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append(
                    {
                        "tool": block["name"],
                        "input": block.get("input", {}),
                    }
                )
    return calls
