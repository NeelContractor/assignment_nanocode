"""Terminal styling, spinner, and display helpers."""

from __future__ import annotations

import json
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from .config import MAX_RESULT_PREVIEW_LENGTH, MAX_BASH_OUTPUT


class Style:
    """ANSI escape codes for terminal output."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    ITALIC = "\033[3m"
    RED = "\033[31m"
    YELLOW = "\033[33m"
    CYAN = "\033[36m"
    GRAY = "\033[90m"


def styled(text: str, *codes: str) -> str:
    """Wrap text in ANSI codes, guarding against non-TTY output."""
    if not sys.stdout.isatty():
        return text
    prefix = "".join(codes)
    return f"{prefix}{text}{Style.RESET}"


def cap_output(text: str, limit: int = MAX_BASH_OUTPUT) -> str:
    """Trim very large output, keeping the head and tail."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return (
        f"{text[:half]}\n... [truncated {len(text) - limit} chars] ...\n{text[-half:]}"
    )


def display_args(args: dict[str, Any]) -> dict[str, Any]:
    """Build a display-safe copy of args, abbreviating large strings."""
    display: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, str) and len(value) > 200:
            display[key] = f"<string: {len(value)} chars>"
        else:
            display[key] = value
    return display


def print_tool_call(name: str, args: dict[str, Any]) -> None:
    """Highlight the tool being called."""
    call = f"{name}({json.dumps(display_args(args), ensure_ascii=False)})"
    print(styled(f"\n⚡ calling {call}", Style.BOLD, Style.CYAN), flush=True)


def print_tool_result(result: str) -> None:
    """Show a truncated preview of the tool's result."""
    preview = cap_output(result, MAX_RESULT_PREVIEW_LENGTH)
    print(styled(f"  ↳ result: {preview}", Style.DIM), flush=True)


@contextmanager
def running_spinner(label: str) -> Iterator[None]:
    """Show an animated spinner while a long-running tool executes."""
    if not sys.stdout.isatty():
        yield
        return

    frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    stop = threading.Event()

    def animate() -> None:
        i = 0
        while not stop.is_set():
            frame = frames[i % len(frames)]
            print(f"\r  {frame} {label} ", end="", flush=True)
            i += 1
            time.sleep(0.1)

    thread = threading.Thread(target=animate, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        print("\r" + " " * 40 + "\r", end="", flush=True)


def print_banner() -> None:
    """Print the application banner (ASCII-safe)."""
    print("==================================================")
    print("  nanocode - a tiny terminal coding agent")
    print("  Type /help for commands, Ctrl+D to quit")
    print("  /rsi and /autoresearch run self-improvement loops")
    print("==================================================")


def print_help() -> None:
    """Print available commands."""
    print(
        styled(
            "\nCommands:\n"
            "  /plan               toggle plan mode (write tools disabled)\n"
            "  /reset              clear the conversation history\n"
            "  /rsi <goal> | <verify_cmd> | [iters] | [min_delta]\n"
            "                      score-gated recursive self-improvement on the harness\n"
            "  /autoresearch <goal> | <verify_cmd> | [iters] | [min_delta]\n"
            "                      score-gated propose/verify/keep/discard experiments\n"
            "  /help               show this help\n"
            "  /quit               exit (same as Ctrl+D)\n"
            "\nPrint NANOCODE_SCORE=<number> from your verifier to enable optimization.\n",
            Style.DIM,
        )
    )
