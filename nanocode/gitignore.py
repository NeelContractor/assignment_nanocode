"""Minimal .gitignore parsing and matching."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Final


def _pattern_to_regex(pattern: str) -> str:
    """Convert a gitignore glob to a regex (supporting **, *, ?, [])."""
    out: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        c = pattern[i]
        if c == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                out.append(".*")
                i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = pattern.find("]", i + 1)
            if j == -1:
                out.append(re.escape(c))
                i += 1
            else:
                out.append(pattern[i : j + 1])
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


@dataclass(frozen=True)
class Rule:
    """A parsed gitignore rule."""

    regex: re.Pattern[str]
    negate: bool = False


def parse_gitignore(path: str) -> list[Rule]:
    """Parse a .gitignore file into a list of rules."""
    rules: list[Rule] = []
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            lines = f.read().splitlines()
    except OSError:
        return rules

    for raw in lines:
        line = raw.rstrip()
        if not line or line.startswith("#"):
            continue
        negate = line.startswith("!")
        if negate:
            line = line[1:]

        dir_only = line.endswith("/")
        pattern = line.strip("/")
        if "/" in pattern:
            core = _pattern_to_regex(pattern)
            regex_str = f"^{core}(?:/.*)?$" if dir_only else f"^{core}$"
        else:
            core = _pattern_to_regex(pattern)
            if dir_only:
                regex_str = rf"(?:^|/){core}(?:/|$)"
            else:
                regex_str = rf"(?:^|/){core}$"

        try:
            rules.append(Rule(re.compile(regex_str), negate))
        except re.error:
            continue
    return rules


def is_ignored(relpath: str, rules: list[Rule]) -> bool:
    """Decide if a file/dir (POSIX relpath) is ignored by the given rules."""
    relpath = relpath.rstrip("/")
    if not relpath:
        return False

    ignored = False
    for rule in rules:
        if rule.regex.search(relpath):
            ignored = not rule.negate
    return ignored


def load_gitignore_rules(root: str) -> list[Rule]:
    """Load the root-level .gitignore file for a directory."""
    return parse_gitignore(os.path.join(root, ".gitignore"))
