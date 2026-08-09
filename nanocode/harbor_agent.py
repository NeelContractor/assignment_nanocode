"""External Harbor agent for Terminal Bench — implements BaseAgent via bash exec.

This mirrors nanocode1's ``harbor_agent.py``: an external agent that plans
locally and executes commands in the task container through Harbor's
``environment.exec()``. Requires the optional ``harbor`` package::

    pip install harbor

Run from this directory::

    harbor run -d terminal-bench/terminal-bench-2-1 \\
        --agent nanocode.harbor_agent:NanocodeHarborAgent \\
        -m "poolside/laguna-s-2.1:free" \\
        -k 5
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from openai import OpenAI

try:
    from harbor.agents.base import BaseAgent
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext
except ImportError:  # pragma: no cover - harbor is an optional dependency.
    BaseAgent, BaseEnvironment, AgentContext = (None, None, None)

MAX_OUTPUT_BYTES = 12000
MAX_EPISODES = 80
DEFAULT_MODEL = "poolside/laguna-s-2.1:free"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

SYSTEM_PROMPT = """You are nanocode, a terminal agent for Terminal Bench.
Solve tasks by calling the bash tool. Work step by step:
1. Inspect the environment (ls, pwd, cat README, etc.)
2. Implement the solution
3. Verify before finishing

When the task is complete, respond with a short summary and do not call bash."""


if BaseAgent is None:  # pragma: no cover - depends on optional 'harbor' install
    def NanocodeHarborAgent(*args: Any, **kwargs: Any):  # type: ignore[misc]
        """Placeholder shown when ``harbor`` is not installed."""
        raise ImportError(
            "nanocode.harbor_agent requires the 'harbor' package. Install it "
            "with `pip install harbor` (or `pip install -e '.[bench]'`)."
        )
else:
    class NanocodeHarborAgent(BaseAgent):

        """External agent: LLM plans locally, executes via environment.exec()."""

        @staticmethod
        def name() -> str:
            return "nanocode"

        def version(self) -> str | None:
            return "1.0.0"

        def __init__(self, logs_dir: Path, model_name: str | None = None, **kwargs: Any):
            super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
            self._model = model_name or os.environ.get("NANOCODE_MODEL", DEFAULT_MODEL)
            self._base_url = os.environ.get("OPENROUTER_BASE_URL", DEFAULT_BASE_URL)
            api_key = (
                self.extra_env.get("OPENROUTER_API_KEY")
                or os.environ.get("OPENROUTER_API_KEY", "")
            )
            if not api_key:
                raise RuntimeError(
                    "OPENROUTER_API_KEY is required. Set it in .env or pass "
                    "--agent-env OPENROUTER_API_KEY=sk-..."
                )
            self.client = OpenAI(base_url=self._base_url, api_key=api_key)
            self._messages: list[dict[str, Any]] = []
            self._input_tokens = 0
            self._output_tokens = 0
            self._episodes_run = 0

        async def setup(self, environment: BaseEnvironment) -> None:
            """Optional sanity check that the task environment is reachable."""
            try:
                result = await environment.exec(command="pwd", timeout_sec=30)
                self.logger.info("Environment ready: cwd=%s", result.stdout.strip())
            except Exception as exc:
                self.logger.warning("Environment setup check failed: %s", exc)

        async def run(
            self,
            instruction: str,
            environment: BaseEnvironment,
            context: AgentContext,
        ) -> None:
            self._messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": instruction},
            ]
            self._input_tokens = 0
            self._output_tokens = 0
            self._episodes_run = 0

            tools = [{
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Run a shell command in the task environment.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Shell command."},
                        },
                        "required": ["command"],
                    },
                },
            }]

            try:
                for episode in range(MAX_EPISODES):
                    self._episodes_run = episode + 1
                    episode_dir = self.logs_dir / f"episode-{episode}"
                    episode_dir.mkdir(parents=True, exist_ok=True)
                    (episode_dir / "messages.json").write_text(
                        json.dumps(self._messages, indent=2), encoding="utf-8"
                    )

                    self.logger.info(
                        "Episode %s: querying model %s", episode, self._model
                    )
                    response = self.client.chat.completions.create(
                        model=self._model,
                        messages=self._messages,
                        tools=tools,
                        tool_choice="auto",
                        temperature=0.2,
                    )
                    if response.usage:
                        self._input_tokens += response.usage.prompt_tokens or 0
                        self._output_tokens += response.usage.completion_tokens or 0
                        self._sync_context(context)

                    choice = response.choices[0]
                    message = choice.message
                    assistant_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": message.content or "",
                    }
                    (episode_dir / "response.json").write_text(
                        json.dumps(
                            {
                                "content": message.content,
                                "tool_calls": [
                                    {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    }
                                    for tc in (message.tool_calls or [])
                                ],
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

                    if not message.tool_calls:
                        self._messages.append(assistant_msg)
                        self.logger.info(
                            "Episode %s: agent finished without tool calls", episode
                        )
                        break

                    assistant_msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in message.tool_calls
                    ]
                    self._messages.append(assistant_msg)

                    for tc in message.tool_calls:
                        try:
                            args = json.loads(tc.function.arguments or "{}")
                        except json.JSONDecodeError as exc:
                            tool_output = f"Invalid JSON arguments: {exc}"
                        else:
                            command = args.get("command", "")
                            self.logger.info("Executing: %s", command[:200])
                            tool_output = await self._exec_bash(environment, command)

                        self._messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": self._truncate(tool_output),
                        })
                        self._sync_context(context)
            finally:
                self._sync_context(context)
                trajectory_path = self.logs_dir / "trajectory.json"
                trajectory_path.write_text(
                    json.dumps(self._messages, indent=2), encoding="utf-8"
                )

        def populate_context_post_run(self, context: AgentContext) -> None:
            """Attach run metadata after log sync."""
            metadata = dict(context.metadata or {})
            metadata.update({
                "episodes": self._episodes_run,
                "model": self._model,
                "trajectory": str(self.logs_dir / "trajectory.json"),
            })
            context.metadata = metadata
            self._sync_context(context)

        def _sync_context(self, context: AgentContext) -> None:
            context.n_input_tokens = self._input_tokens
            context.n_output_tokens = self._output_tokens

        async def _exec_bash(self, environment: BaseEnvironment, command: str) -> str:
            if not command.strip():
                return "Error: empty command"
            try:
                result = await environment.exec(command=command, timeout_sec=120)
                parts = []
                if result.stdout:
                    parts.append(f"STDOUT:\n{result.stdout}")
                if result.stderr:
                    parts.append(f"STDERR:\n{result.stderr}")
                parts.append(f"EXIT CODE: {result.return_code}")
                return "\n".join(parts)
            except TimeoutError:
                return "Error: command timed out after 120s"
            except Exception as exc:
                return f"Error executing command: {exc}"

        def _truncate(self, text: str) -> str:
            encoded = text.encode("utf-8")
            if len(encoded) <= MAX_OUTPUT_BYTES:
                return text
            half = MAX_OUTPUT_BYTES // 2
            first = encoded[:half].decode("utf-8", errors="ignore")
            last = encoded[-half:].decode("utf-8", errors="ignore")
            return f"{first}\n[... truncated ...]\n{last}"
