"""Safe, score-aware primitives shared by nanocode's improvement loops."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import IGNORED_DIRS

SCORE_PATTERN = re.compile(r"(?:NANOCODE_SCORE|score)\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.I)
LOG_DIRS = {"rsi_logs", "autoresearch_logs", "runs"}


@dataclass(frozen=True)
class Verification:
    passed: bool
    output: str
    score: float | None


class WorkspaceSnapshot:
    """A scoped rollback boundary which leaves pre-existing Git state alone."""

    def __init__(self, root: Path, allowed_files: tuple[str, ...] | None = None):
        self.root = root.resolve()
        self.allowed_files = set(allowed_files or ())
        self.files = self._capture()

    def _paths(self) -> list[Path]:
        if self.allowed_files:
            return [self.root / name for name in self.allowed_files]
        skipped = IGNORED_DIRS | LOG_DIRS
        return [
            path
            for path in self.root.rglob("*")
            if path.is_file()
            and not any(part in skipped for part in path.parts)
        ]

    def _capture(self) -> dict[str, bytes]:
        return {
            str(path.relative_to(self.root)): path.read_bytes()
            for path in self._paths()
            if path.exists() and path.is_file()
        }

    def changed_files(self) -> list[str]:
        now = self._capture()
        names = set(self.files) | set(now)
        return sorted(name for name in names if self.files.get(name) != now.get(name))

    def restore(self) -> None:
        current = self._capture()
        for name in set(current) - set(self.files):
            (self.root / name).unlink(missing_ok=True)
        for name, content in self.files.items():
            path = self.root / name
            if not path.exists() or path.read_bytes() != content:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)


def run_verification(command: str, timeout: int = 180) -> Verification:
    """Run a verifier. Emit ``NANOCODE_SCORE=<number>`` to enable optimization."""
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=timeout
        )
        output = (result.stdout + result.stderr).strip()
        scores = SCORE_PATTERN.findall(output)
        return Verification(
            result.returncode == 0, output, float(scores[-1]) if scores else None
        )
    except subprocess.TimeoutExpired:
        return Verification(False, f"Verify command timed out after {timeout}s", None)
    except Exception as exc:
        return Verification(False, f"Verify error: {exc}", None)


def is_improvement(
    candidate: Verification, baseline: Verification, min_delta: float = 0.0
) -> bool:
    if not candidate.passed:
        return False
    if candidate.score is None or baseline.score is None:
        return True
    return candidate.score > baseline.score + min_delta