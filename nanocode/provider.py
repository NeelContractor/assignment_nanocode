"""Provider/model-agnostic response parsing.

The OpenAI SDK is used as the transport layer, but providers vary in how they
stream content, reasoning, and tool calls. This module normalizes those
differences so the agent works with any OpenAI-compatible model:

* content may arrive as a plain string, a list of content blocks, or a dict
* reasoning may be under ``reasoning``, ``reasoning_content``, or
  ``reasoning_details`` and may be a string, list, or list-of-objects
* tool calls may use ``tool_calls`` (new) or ``function_call`` (legacy), and
  arguments may arrive as a JSON string or an already-parsed dict
* chunk objects may be SDK objects or plain dicts
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Iterator


def get(obj: Any, name: str, default: Any = None) -> Any:
    """Fetch an attribute (object) or key (dict) without raising."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def extract_content(delta: Any) -> str:
    """Normalize streaming content to a plain string."""
    content = get(delta, "content", None)
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            text = get(block, "text", None) or get(block, "content", None)
            if text:
                parts.append(str(text))
        return "".join(parts)
    return str(content)


def extract_reasoning(delta: Any) -> str:
    """Extract reasoning text from any known reasoning field."""
    for name in ("reasoning", "reasoning_content", "reasoning_details"):
        value = get(delta, name, None)
        if not value:
            continue
        if isinstance(value, list):
            parts: list[str] = []
            for part in value:
                if isinstance(part, str):
                    parts.append(part)
                    continue
                text = (
                    get(part, "text", None)
                    or get(part, "summary", None)
                    or get(part, "content", None)
                )
                parts.append(str(text) if text else "")
            value = "".join(parts)
        elif isinstance(value, dict):
            value = value.get("text") or value.get("summary") or value.get("content")
        if value:
            return str(value)
    return ""


def normalize_arguments(arguments: Any) -> str:
    """Normalize tool-call arguments to a JSON string."""
    if isinstance(arguments, dict):
        return json.dumps(arguments, ensure_ascii=False)
    if arguments is None:
        return ""
    return str(arguments)


def iter_tool_calls(delta: Any) -> Iterator[dict[str, Any]]:
    """Yield normalized tool-call deltas: {index, id, name, arguments}.

    Handles ``delta.tool_calls`` (current) and legacy ``delta.function_call``,
    with object or dict chunk shapes.
    """
    tool_calls = get(delta, "tool_calls", None) or []
    for i, tc in enumerate(tool_calls):
        fn = get(tc, "function", None)
        yield {
            "index": get(tc, "index", i),
            "id": get(tc, "id", "") or "",
            "name": get(fn, "name", "") or "" if fn else "",
            "arguments": normalize_arguments(get(fn, "arguments", "") if fn else ""),
        }

    legacy = get(delta, "function_call", None)
    if legacy and not tool_calls:
        yield {
            "index": 0,
            "id": get(legacy, "id", "") or "",
            "name": get(legacy, "name", "") or "",
            "arguments": normalize_arguments(get(legacy, "arguments", "") or ""),
        }


def ensure_call_id(call_id: str, index: int) -> str:
    """Return a valid tool_call_id, synthesizing one when the provider omits it."""
    return call_id if call_id.strip() else f"call_{index}"


# ---------------------------------------------------------------------------
# Non-streaming fallback: wrap a single ChatCompletion as a stream of chunks.
# ---------------------------------------------------------------------------
class _Delta:
    def __init__(self, content="", reasoning="", tool_calls=None):
        self.content = content
        self.reasoning = reasoning
        self.reasoning_content = reasoning
        self.reasoning_details = reasoning
        self.tool_calls = tool_calls or []
        self.function_call = None


class _Choice:
    def __init__(self, delta, finish_reason=None):
        self.delta = delta
        self.finish_reason = finish_reason


class _Chunk:
    def __init__(self, choices):
        self.choices = choices


def completion_to_chunks(completion: Any) -> Iterator[Any]:
    """Convert a non-streaming completion into a single synthetic chunk."""
    choices = get(completion, "choices", None) or []
    choice = choices[0] if choices else {}
    message = get(choice, "message", {})
    finish = get(choice, "finish_reason", None)

    content = get(message, "content", "") or ""
    reasoning = (
        get(message, "reasoning_content", "")
        or get(message, "reasoning", "")
        or get(message, "reasoning_details", "")
    )

    tool_calls: list[dict[str, Any]] = []
    raw_calls = get(message, "tool_calls", None) or []
    for i, tc in enumerate(raw_calls):
        fn = get(tc, "function", {})
        tool_calls.append(
            {
                "index": i,
                "id": get(tc, "id", "") or f"call_{i}",
                "function": {
                    "name": get(fn, "name", "") or "",
                    "arguments": normalize_arguments(get(fn, "arguments", "")),
                },
            }
        )

    if finish is None:
        finish = "tool_calls" if tool_calls else "stop"

    delta = _Delta(content=content, reasoning=str(reasoning), tool_calls=tool_calls)
    yield _Chunk([_Choice(delta, finish_reason=finish)])
