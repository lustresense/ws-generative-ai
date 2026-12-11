"""Tool schemas and implementations for Project 02 — Autonomous AI Agent."""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime

from backend import memory

# Anthropic Messages API tool schemas (name, description, input_schema)
TOOL_SCHEMAS = [
    {
        "name": "calculator",
        "description": (
            "Evaluate mathematical expressions safely. Supports Python math syntax "
            "including math.sqrt(), math.pi, pow(), abs(), and round()."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Python math expression to evaluate",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "python_repl",
        "description": (
            "Execute Python code in an isolated subprocess with a 15-second timeout "
            "and return stdout/stderr. Use for data analysis or complex computations."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute",
                }
            },
            "required": ["code"],
        },
    },
    {
        "name": "web_search",
        "description": (
            "MOCK web search returning simulated top 3 results with titles and snippets. "
            "Replace with a live search API (Brave, Serper, Tavily) for production."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_datetime",
        "description": "Get the current local date and time.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "save_note",
        "description": "Save a note or intermediate result to persistent session memory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Short title for the note",
                },
                "content": {
                    "type": "string",
                    "description": "Note content",
                },
            },
            "required": ["title", "content"],
        },
    },
]

_ALLOWED_MATH_NAMES: dict = {
    k: v for k, v in math.__dict__.items() if not k.startswith("_")
}
_ALLOWED_MATH_NAMES.update(
    {
        "abs": abs,
        "round": round,
        "pow": pow,
        "min": min,
        "max": max,
        "math": math,
    }
)

_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Attribute,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
)


def calculator(expression: str) -> str:
    """Safely evaluate a mathematical expression using a restricted namespace and AST check."""
    try:
        tree = ast.parse(expression, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_AST_NODES):
                return f"Error: Disallowed expression construct: {type(node).__name__}"
            if isinstance(node, ast.Attribute):
                if not isinstance(node.value, ast.Name) or node.value.id != "math":
                    return f"Error: Disallowed attribute access: {node.attr}"
                if node.attr.startswith("_") or node.attr not in _ALLOWED_MATH_NAMES:
                    return f"Error: Disallowed math attribute: {node.attr}"

        code = compile(tree, "<calculator>", "eval")
        for name in code.co_names:
            if name not in _ALLOWED_MATH_NAMES:
                return f"Error: Disallowed name: {name}"

        result = eval(code, {"__builtins__": {}}, _ALLOWED_MATH_NAMES)
        value = round(float(result), 8)
        if value.is_integer():
            return str(int(value)) if "." not in str(result) else str(value)
        return str(value)
    except Exception as exc:
        return f"Error: {exc}"


def python_repl(code: str, timeout: int = 15) -> str:
    """Execute Python code in a temporary .py file via subprocess with timeout."""
    fname = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            encoding="utf-8",
        ) as handle:
            handle.write(code)
            fname = handle.name

        result = subprocess.run(
            [sys.executable, fname],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = (result.stdout + result.stderr).strip()
        return output[:3000] if output else "(no output)"
    except subprocess.TimeoutExpired:
        return f"Error: execution timed out ({timeout} second limit)"
    except Exception as exc:
        return f"Error: {exc}"
    finally:
        if fname and os.path.exists(fname):
            os.unlink(fname)


def web_search(query: str) -> str:
    """
    MOCK web search. Replace with a real search API (Brave, Serper, Tavily)
    by swapping this implementation — the schema and agent loop stay the same.
    """
    slug = query.strip().replace(" ", "-").lower() or "topic"
    payload = {
        "mock": True,
        "source": "MOCK",
        "note": "MOCK: Simulated web search results. Not live internet data.",
        "query": query,
        "results": [
            {
                "title": f"[MOCK] Understanding {query} — Comprehensive Guide",
                "url": f"https://example.com/{slug}",
                "snippet": (
                    f"{query} involves structured workflows, reasoning loops, and "
                    "tool orchestration to ground answers in verifiable steps."
                ),
            },
            {
                "title": f"[MOCK] {query} — Architecture Overview",
                "url": f"https://research.example.com/{slug}",
                "snippet": (
                    f"Modern implementations of {query} use state graphs, persistent "
                    "checkpoints, and streaming event protocols."
                ),
            },
            {
                "title": f"[MOCK] Practical {query} Implementation Guide",
                "url": f"https://docs.example.com/{slug}",
                "snippet": (
                    f"Best practices for {query} cover bounded iteration limits, "
                    "isolated tool execution, and clear error boundaries."
                ),
            },
        ],
    }
    return json.dumps(payload, indent=2)


def get_datetime() -> str:
    """Return the current local date and time as a readable string."""
    return datetime.now().strftime("%A, %B %d, %Y at %H:%M:%S")


def save_note(title: str, content: str, session_id: str = "default") -> str:
    """Persist a note for the current session in SQLite."""
    memory.save_note(title=title, content=content, session_id=session_id)
    return f"Note '{title}' saved successfully."


def get_notes(session_id: str = "default") -> list[dict]:
    """Return all notes stored in SQLite for the given session_id."""
    return memory.get_notes(session_id=session_id)


TOOL_FUNCTIONS = {
    "calculator": calculator,
    "python_repl": python_repl,
    "web_search": web_search,
    "get_datetime": get_datetime,
    "save_note": save_note,
}
