"""TerminalBench integration for nanocode.

A ``BaseAgent`` subclass that lets nanocode run as a TerminalBench agent via::

    tb run --agent-import-path nanocode.tbench_agent:TerminalBenchAgent

The harness runs headless (no human to approve tool calls), so the agent runs
``run_agent`` with ``AgentConfig(auto_approve=True)`` and never prompts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from terminal_bench.agents.base_agent import AgentResult, BaseAgent
from terminal_bench.agents.failure_mode import FailureMode
from terminal_bench.terminal.tmux_session import TmuxSession

from .agent import get_system_prompt, run_agent
from .models import AgentConfig
from .session_bridge import set_session
from .tools import get_all_tools

_AGENT_NAME = "nanocode"


class TerminalBenchAgent(BaseAgent):
    """Run ``run_agent`` against a TerminalBench task instruction."""

    @staticmethod
    def name() -> str:
        return _AGENT_NAME

    def perform_task(
        self,
        instruction: str,
        session: TmuxSession,
        logging_dir: Path | None = None,
    ) -> AgentResult:
        del logging_dir
        # Route bash/file tools into the task container so writes reach the test.
        set_session(session)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": get_system_prompt()},
            {"role": "user", "content": instruction},
        ]
        tools = get_all_tools()

        run_agent(
            messages,
            tools,
            config=AgentConfig(auto_approve=True),
        )

        return AgentResult(
            total_input_tokens=0,
            total_output_tokens=0,
            failure_mode=FailureMode.NONE,
        )