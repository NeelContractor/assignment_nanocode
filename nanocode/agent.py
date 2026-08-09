"""Agent loop, streaming parser, retries, and conversation management."""

from __future__ import annotations

import contextvars
import json
import os
import platform
import sys
import time
from functools import lru_cache
from typing import Any

from openai import APIConnectionError, APIStatusError, RateLimitError

from .config import MAX_HISTORY_MESSAGES, MAX_RETRIES, MODEL, client
from . import provider, repl
from .models import AgentConfig, Tool, ToolCall
from .ui import (
    display_args,
    print_tool_call,
    print_tool_result,
    running_spinner,
    styled,
    Style,
)

# Tracks the current agent's messages so sub-agents can inherit context.
current_context: contextvars.ContextVar[list[dict[str, Any]]] = contextvars.ContextVar(
    "current_messages", default=[]
)


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_system_prompt() -> str:
    """Generate the system prompt with environment info."""
    env_info = (
        f"cwd: {os.getcwd()}\n"
        f"os: {platform.system()}\n"
        f"files in cwd: {', '.join(sorted(os.listdir()))}"
    )
    prompt = (
        "You are nanocode, a terminal coding agent. Be concise. "
        "Prefer tools over guessing.\n"
        "Use the todo_write tool to plan any task with more than a couple of steps.\n"
        "Large outputs from grep/bash/web_fetch are stored as variables "
        "(e.g. _var_1) instead of shown in full. Use python_repl to filter or "
        "inspect them, or recursive_query to ask questions about them, rather "
        "than re-running the same expensive command. Don't read a stored "
        "variable back into the conversation unless truly necessary.\n\n"
        f"Environment:\n{env_info}"
    )

    if os.path.exists("NANOCODE.md"):
        try:
            with open("NANOCODE.md", encoding="utf-8") as f:
                prompt += f"\n\nProject instructions:\n{f.read()}"
        except Exception:
            pass

    return prompt


# ---------------------------------------------------------------------------
# Conversation management
# ---------------------------------------------------------------------------
# Tool results below this length are dropped outright during pruning; anything
# larger is offloaded into the REPL namespace and kept as a short pointer.
MIN_OFFLOAD_CONTENT_LENGTH: int = 200


def prune_messages(
    messages: list[dict[str, Any]], max_messages: int = MAX_HISTORY_MESSAGES
) -> list[dict[str, Any]]:
    """Trim old history in place, preserving tool-call grouping and system prompt.

    Long tool results that fall outside the retained window are not lost:
    their content is stored in the REPL namespace (via ``repl.store``) and the
    conversation keeps a short summary note with the variable names, so the
    assistant can still inspect them via ``python_repl``/``recursive_query``.
    Trivially short results are dropped outright.

    The list is pruned in place (``messages[:]``) so callers that ignore the
    return value still get their history trimmed, and any ContextVar aliases
    keep pointing at the same (now trimmed) list.
    """
    system = [m for m in messages if m.get("role") == "system"]
    rest = [m for m in messages if m.get("role") != "system"]

    if len(rest) <= max_messages:
        return messages

    start = len(rest) - max_messages
    # Don't split a tool-call group: walk back over leading tool messages so the
    # first kept message is an assistant/user message whose replies are included.
    while start > 0 and rest[start].get("role") == "tool":
        start -= 1

    # Offload dropped long tool results into the REPL namespace. The dropped
    # tool messages themselves cannot be kept: a bare "tool" pointer would
    # dangle (its assistant tool_calls message is gone), which providers
    # reject. Instead we summarize the offloaded variable names once.
    offloaded: list[str] = []
    for m in rest[:start]:
        if m.get("role") != "tool":
            continue
        content = m.get("content")
        if not isinstance(content, str) or len(content) < MIN_OFFLOAD_CONTENT_LENGTH:
            continue
        offloaded.append(repl.store(content))

    kept = rest[start:]
    if offloaded:
        note = (
            "Earlier tool results were pruned from the conversation. Their "
            "content is stored in the REPL namespace; inspect it with "
            "python_repl or recursive_query if needed: "
            + ", ".join(offloaded)
        )
        if kept and kept[0].get("role") == "user":
            # Avoid two consecutive user messages: fold the note into the
            # already-retained user message.
            kept[0] = {
                "role": "user",
                "content": str(kept[0].get("content", "")) + "\n\n" + note,
            }
        else:
            kept.insert(0, {"role": "user", "content": note})

    messages[:] = system + kept
    return messages


# ---------------------------------------------------------------------------
# Streaming / parsing
# ---------------------------------------------------------------------------
def parse_tool_calls(stream) -> tuple[str, list[ToolCall], str | None]:
    """Parse the streaming response for content and tool calls."""
    reply = ""
    tool_calls: list[ToolCall] = []
    finish_reason = None
    in_reasoning = False

    for chunk in stream:
        choices = provider.get(chunk, "choices", None) or []
        if not choices:
            continue

        choice = choices[0]
        delta = provider.get(choice, "delta", {})
        if delta is None:
            delta = {}

        # Reasoning (from reasoning-capable models) shown dimmed and italic,
        # printed continuously without fragmenting across chunks.
        reasoning = provider.extract_reasoning(delta)
        if reasoning:
            if not in_reasoning:
                print(
                    styled("\n💭 ", Style.DIM, Style.ITALIC, Style.GRAY),
                    end="",
                    flush=True,
                )
                in_reasoning = True
            print(
                styled(reasoning, Style.DIM, Style.ITALIC, Style.GRAY),
                end="",
                flush=True,
            )

        # Regular content streamed to the terminal (string or block lists).
        content = provider.extract_content(delta)
        if content:
            if in_reasoning:
                print()
                in_reasoning = False
            print(content, end="", flush=True)
            reply += content

        for tc in provider.iter_tool_calls(delta):
            while len(tool_calls) <= tc["index"]:
                tool_calls.append(ToolCall(id="", name=""))
            call = tool_calls[tc["index"]]
            if not call.id:
                call.id = provider.ensure_call_id(tc["id"], tc["index"])
            call.name += tc["name"]
            call.arguments += tc["arguments"]

        finish = provider.get(choice, "finish_reason", None)
        if finish:
            finish_reason = finish

    if in_reasoning:
        print()

    print()  # newline after the streamed response
    return reply, tool_calls, finish_reason


def get_user_approval(tool: Tool, args: dict[str, Any]) -> bool:
    """Prompt the user for approval before executing a write tool."""
    preview = json.dumps(display_args(args), ensure_ascii=False)
    try:
        answer = input(f"{tool.name}({preview}) [y/n] ")
        return answer.strip().lower() == "y"
    except (EOFError, KeyboardInterrupt):
        return False


def tool_result_message(tool_call_id: str, content: str) -> dict[str, Any]:
    """Build a tool result message for the conversation."""
    return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


# ---------------------------------------------------------------------------
# API calls with retry
# ---------------------------------------------------------------------------
# Set once a provider rejects the `tools` parameter; disables tools for the run.
_tools_unsupported = False


def create_completion(
    messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]
):
    """Create a completion with graceful model fallbacks.

    * retries transient errors (rate limits, 5xx, connection errors)
    * falls back to non-streaming if the model rejects streaming
    * degrades to a tool-less chat if the model does not support tools
    """
    global _tools_unsupported

    retryable = (RateLimitError, APIConnectionError, APIStatusError)
    use_tools = bool(tool_schemas) and not _tools_unsupported

    kwargs: dict[str, Any] = {"model": MODEL, "messages": messages, "stream": True}
    if use_tools:
        kwargs["tools"] = tool_schemas

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = client.chat.completions.create(**kwargs)
            if kwargs["stream"]:
                return result
            return provider.completion_to_chunks(result)
        except retryable as e:
            status = getattr(e, "status_code", None)
            message_lower = str(e).lower()
            is_client_error = (
                status is not None and status != 429 and 400 <= status < 500
            )

            # Model does not support tools -> degrade to a tool-less chat.
            if is_client_error and use_tools and "tool" in message_lower:
                _tools_unsupported = True
                use_tools = False
                kwargs.pop("tools", None)
                print(
                    styled(
                        "\n⚠ this model does not support tools; continuing without them.",
                        Style.DIM,
                        Style.YELLOW,
                    ),
                    file=sys.stderr,
                )
                continue

            # Model does not support streaming -> fall back to non-streaming.
            if is_client_error and kwargs.get("stream") and "stream" in message_lower:
                kwargs["stream"] = False
                print(
                    styled(
                        "\n⚠ streaming not supported by this model; falling back to non-streaming.",
                        Style.DIM,
                        Style.YELLOW,
                    ),
                    file=sys.stderr,
                )
                continue

            if is_client_error:
                raise
            if attempt == MAX_RETRIES:
                raise
            delay = 2**attempt
            print(
                styled(
                    f"\n⚠ API error ({status or type(e).__name__}); "
                    f"retrying in {delay}s...",
                    Style.DIM,
                    Style.YELLOW,
                ),
                file=sys.stderr,
            )
            time.sleep(delay)


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------
def _needs_approval(tool: Tool, args: dict[str, Any]) -> bool:
    """Decide whether a tool call needs user approval."""
    if tool.is_read_only:
        return False
    auto_approved = getattr(tool, "is_auto_approved", None)
    if callable(auto_approved):
        command = args.get("command", "")
        return not auto_approved(command)
    return True


def run_agent(
    messages: list[dict[str, Any]],
    tools: list[Tool],
    config: AgentConfig | None = None,
) -> str:
    """Run the agent loop with the given messages and tools."""
    config = config or AgentConfig()
    tools_by_name = {t.name: t for t in tools}
    tool_schemas = [t.to_schema() for t in tools]

    token = current_context.set(messages)
    reply = ""

    try:
        for iteration in range(1, config.max_iterations + 1):
            prune_messages(messages)

            if iteration > 1:
                print(
                    styled(
                        f"\n🔁 iteration {iteration}/{config.max_iterations}",
                        Style.DIM,
                    ),
                    flush=True,
                )

            try:
                stream = create_completion(messages, tool_schemas)
            except Exception as e:
                print(
                    styled(f"\nError calling API: {e}", Style.RED),
                    file=sys.stderr,
                )
                return f"Error: {e}"

            reply, tool_calls, _finish_reason = parse_tool_calls(stream)

            if tool_calls:
                assistant_msg = {
                    "role": "assistant",
                    "content": reply,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
                messages.append(assistant_msg)

                for tc in tool_calls:
                    try:
                        args = json.loads(tc.arguments)
                    except json.JSONDecodeError as e:
                        messages.append(
                            tool_result_message(
                                tc.id, f"Error parsing arguments: {e}"
                            )
                        )
                        continue

                    if not isinstance(args, dict):
                        messages.append(
                            tool_result_message(
                                tc.id,
                                f"Error: arguments must be a JSON object, "
                                f"got {type(args).__name__}",
                            )
                        )
                        continue

                    tool = tools_by_name.get(tc.name)
                    if not tool:
                        messages.append(
                            tool_result_message(
                                tc.id, f"Error: Unknown tool {tc.name}"
                            )
                        )
                        continue

                    missing = [k for k in tool.required_args() if k not in args]
                    if missing:
                        messages.append(
                            tool_result_message(
                                tc.id,
                                "Error: missing required arguments: "
                                + ", ".join(missing),
                            )
                        )
                        continue

                    # Plan mode restricts write tools.
                    if config.plan_mode and not tool.is_read_only:
                        messages.append(
                            tool_result_message(
                                tc.id,
                                "Plan mode is on: write tools are disabled. "
                                "Present a plan and ask the user to approve it.",
                            )
                        )
                        continue

                    # Approval gate for write tools.
                    if not config.auto_approve and _needs_approval(tool, args):
                        if not get_user_approval(tool, args):
                            messages.append(
                                tool_result_message(
                                    tc.id, "User denied the tool call."
                                )
                            )
                            continue

                    print_tool_call(tool.name, args)
                    with running_spinner(f"running {tool.name}..."):
                        try:
                            result = tool.execute(args)
                        except Exception as e:
                            result = f"Error executing {tc.name}: {e}"
                    print_tool_result(result)

                    messages.append(tool_result_message(tc.id, result))
            else:
                messages.append({"role": "assistant", "content": reply})
                return reply

        # The iteration budget was exhausted without a final answer.
        message = (
            f"(reached iteration limit of {config.max_iterations}; "
            "response may be incomplete)"
        )
        print(styled(f"\n{message}", Style.DIM, Style.YELLOW), flush=True)
        messages.append({"role": "assistant", "content": reply})
        return reply
    finally:
        current_context.reset(token)
