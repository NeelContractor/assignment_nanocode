"""Data models and the base Tool class."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolCall:
    """Represents a tool call from the LLM."""

    id: str
    name: str
    arguments: str = ""


@dataclass
class AgentConfig:
    """Configuration for the agent."""

    auto_approve: bool = False
    plan_mode: bool = False
    max_iterations: int = 50


class Tool:
    """Base class for all tools.

    Subclasses receive their own deep copy of ``parameters`` and each instance
    gets another copy, so no shared mutable state exists between tools or
    instances.
    """

    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {}
    is_read_only: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls.parameters = deepcopy(cls.parameters)

    def __init__(self) -> None:
        self.parameters = deepcopy(self.parameters)

    def execute(self, args: dict[str, Any]) -> str:
        """Execute the tool with the given arguments."""
        raise NotImplementedError

    def required_args(self) -> list[str]:
        """Return the argument names the schema marks as required."""
        return list(self.parameters.get("required", []))

    def to_schema(self) -> dict[str, Any]:
        """Convert the tool to an OpenAI function schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
