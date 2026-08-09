"""Score-gated autoresearch: propose, verify, retain only real improvements."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .agent import get_system_prompt, run_agent
from .experiment import WorkspaceSnapshot, is_improvement, run_verification
from .models import AgentConfig
from .tools import get_all_tools

AUTORESEARCH_LOG_DIR = Path("autoresearch_logs")

AUTORESEARCH_SUFFIX = """
You are in score-gated autoresearch mode. Run exactly one small, reversible
experiment. Inspect before editing, state a hypothesis, implement it, then stop.
The verifier is the source of truth. If it emits NANOCODE_SCORE=<number>, higher
is better and only a strict improvement is retained. Never edit benchmarks,
verification scripts, or experiment logs to manufacture a win.
"""


@dataclass
class AutoresearchExperiment:
    iteration: int
    hypothesis: str
    verify_passed: bool
    verify_output: str
    score: float | None
    baseline_score: float | None
    files_changed: list[str] = field(default_factory=list)
    kept: bool = False
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass
class AutoresearchLoop:
    goal: str
    verify_command: str
    max_iterations: int = 10
    min_delta: float = 0.0
    log_dir: Path = AUTORESEARCH_LOG_DIR

    def __post_init__(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiments: list[AutoresearchExperiment] = []

    def _save_log(self) -> None:
        path = self.log_dir / f"run_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.json"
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
        print(f"Autoresearch log: {path}")

    def run(self) -> str:
        tools = get_all_tools()
        best = run_verification(self.verify_command)
        lines = [
            f"Goal: {self.goal}",
            f"Baseline: {'PASS' if best.passed else 'FAIL'} score={best.score}",
        ]
        print(f"\n=== Autoresearch: {self.goal} ===\n{lines[-1]}")
        for i in range(1, self.max_iterations + 1):
            print(f"\n--- experiment {i}/{self.max_iterations} ---")
            snapshot = WorkspaceSnapshot(Path.cwd())
            baseline_score = best.score
            prompt = (
                f"Experiment {i}/{self.max_iterations}\n"
                f"Goal: {self.goal}\n"
                f"Verifier: {self.verify_command}\n"
                f"Current best score: {best.score}\n"
                "Perform one experiment only. Do not run the verifier; the harness "
                "does that."
            )
            try:
                run_agent(
                    [
                        {
                            "role": "system",
                            "content": get_system_prompt() + AUTORESEARCH_SUFFIX,
                        },
                        {"role": "user", "content": prompt},
                    ],
                    tools,
                    config=AgentConfig(auto_approve=True, max_iterations=8),
                )
            except KeyboardInterrupt:
                snapshot.restore()
                print(
                    "Experiment interrupted; workspace restored to its pre-experiment state."
                )
                raise
            candidate = run_verification(self.verify_command)
            changed = snapshot.changed_files()
            kept = is_improvement(candidate, best, self.min_delta)
            if kept:
                best = candidate
                print(
                    f"KEPT: score={candidate.score}, changed={changed or ['no source changes']}"
                )
            else:
                snapshot.restore()
                print(
                    f"DISCARDED: score={candidate.score}; restored only this experiment's files"
                )
            self.experiments.append(
                AutoresearchExperiment(
                    i,
                    self.goal,
                    candidate.passed,
                    candidate.output[:2000],
                    candidate.score,
                    baseline_score,
                    changed if kept else [],
                    kept,
                )
            )
            lines.append(f"Iter {i}: {'KEPT' if kept else 'DISCARDED'} score={candidate.score}")
        self._save_log()
        return "\n".join(lines)


def run_autoresearch(
    goal: str, verify_command: str, max_iterations: int = 10, min_delta: float = 0.0
) -> str:
    return AutoresearchLoop(goal, verify_command, max_iterations, min_delta).run()