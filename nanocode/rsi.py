"""Recursive self-improvement with score gates and harness-only rollback."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .agent import get_system_prompt, run_agent
from .experiment import WorkspaceSnapshot, is_improvement, run_verification
from .models import AgentConfig
from .tools import get_all_tools

RSI_LOG_DIR = Path("rsi_logs")

# Harness files eligible for RSI, relative to the project root (repo dir).
IMPROVABLE_FILES = (
    "nanocode/agent.py",
    "nanocode/tools.py",
    "nanocode/cli.py",
    "nanocode/config.py",
    "nanocode/harbor_agent.py",
    "NANOCODE.md",
)

RSI_SYSTEM_SUFFIX = """
You are improving nanocode itself. Change only the explicitly allowed harness files.
Make one small, testable change per iteration. Inspect the current implementation
first. The evaluator, not prose, decides whether the change survives. Do not edit
the verifier, logs, or unrelated files. Preserve compatibility and report the
hypothesis in your final response.
"""


@dataclass
class RSIExperiment:
    iteration: int
    hypothesis: str
    files_changed: list[str]
    verify_command: str
    verify_output: str
    score: float | None
    baseline_score: float | None
    kept: bool
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass
class RSILoop:
    goal: str
    verify_command: str
    max_iterations: int = 5
    min_delta: float = 0.0
    log_dir: Path = RSI_LOG_DIR

    def __post_init__(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiments: list[RSIExperiment] = []

    def _save_log(self) -> None:
        path = self.log_dir / f"rsi_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.json"
        path.write_text(
            json.dumps(
                {
                    "goal": self.goal,
                    "verify_command": self.verify_command,
                    "min_delta": self.min_delta,
                    "experiments": [asdict(e) for e in self.experiments],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"RSI log saved to {path}")

    def _proven_file_names(self) -> list[str]:
        """List harness files that actually exist in the workspace."""
        import os
        return [f for f in IMPROVABLE_FILES if (Path.cwd() / f).exists()]

    def run(self) -> str:
        best = run_verification(self.verify_command, timeout=120)
        tools = get_all_tools()
        summary = [
            f"RSI goal: {self.goal}",
            f"Baseline: {'PASS' if best.passed else 'FAIL'} score={best.score}",
        ]
        print(f"\n=== RSI loop: {self.goal} ===\n{summary[-1]}")
        for iteration in range(1, self.max_iterations + 1):
            print(f"\n--- RSI iteration {iteration}/{self.max_iterations} ---")
            snapshot = WorkspaceSnapshot(Path.cwd(), IMPROVABLE_FILES)
            baseline_score = best.score
            prompt = (
                f"RSI iteration {iteration}/{self.max_iterations}\n"
                f"Goal: {self.goal}\n"
                f"Verify command: {self.verify_command}\n"
                f"Best score: {best.score}\n"
                f"Allowed files: {', '.join(self._proven_file_names())}\n"
                "Implement exactly one targeted improvement, then stop without "
                "running the verifier."
            )
            try:
                run_agent(
                    [
                        {
                            "role": "system",
                            "content": get_system_prompt() + RSI_SYSTEM_SUFFIX,
                        },
                        {"role": "user", "content": prompt},
                    ],
                    tools,
                    config=AgentConfig(auto_approve=True, max_iterations=8),
                )
            except KeyboardInterrupt:
                snapshot.restore()
                print(
                    "RSI interrupted; harness restored to its pre-experiment state."
                )
                raise
            candidate = run_verification(self.verify_command, timeout=120)
            changed = snapshot.changed_files()
            kept = is_improvement(candidate, best, self.min_delta)
            if kept:
                best = candidate
                print(f"KEPT: score={candidate.score}, files={changed or ['none']}")
            else:
                snapshot.restore()
                print("DISCARDED: no verified improvement; harness restored")
            self.experiments.append(
                RSIExperiment(
                    iteration,
                    self.goal,
                    changed if kept else [],
                    self.verify_command,
                    candidate.output[:2000],
                    candidate.score,
                    baseline_score,
                    kept,
                )
            )
            summary.append(f"Iter {iteration}: {'KEPT' if kept else 'DISCARDED'} score={candidate.score}")
        self._save_log()
        return "\n".join(summary)


def run_rsi(
    goal: str, verify_command: str, max_iterations: int = 5, min_delta: float = 0.0
) -> str:
    return RSILoop(goal, verify_command, max_iterations, min_delta).run()