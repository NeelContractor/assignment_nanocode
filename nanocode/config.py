"""Configuration, environment validation, and shared constants."""

from __future__ import annotations

import os
import sys
from typing import Final

from openai import OpenAI
from dotenv import load_dotenv

# Load .env from the current directory, falling back to the project root so the
# CLI works when invoked from anywhere (not just the repo directory).
load_dotenv()
load_dotenv(
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"),
    override=False,
)

BASE_URL: Final[str] = os.environ.get("BASE_URL", "https://openrouter.ai/api/v1")
MODEL: Final[str] = os.environ.get("MODEL", "poolside/laguna-s-2.1:free")

MAX_WEB_CONTENT_LENGTH: Final[int] = 5000
MAX_RESULT_PREVIEW_LENGTH: Final[int] = 800
MAX_BASH_OUTPUT: Final[int] = 100_000
MAX_GREP_FILE_SIZE: Final[int] = 1_000_000  # ~1 MB
MAX_GREP_RESULTS: Final[int] = 200
MAX_HISTORY_MESSAGES: Final[int] = 40
MAX_RETRIES: Final[int] = 3
MAX_CACHE_ENTRIES: Final[int] = 100
BASH_TIMEOUT: Final[int] = 30
WEB_TIMEOUT: Final[int] = 30

# Results longer than this are stored in the REPL namespace instead of being
# returned to the model in full (see repl.store / the offload message).
OFFLOAD_THRESHOLD_CHARS: Final[int] = 4000

# Directories skipped during recursive searches.
IGNORED_DIRS: Final[set[str]] = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    "node_modules",
    "venv",
    ".venv",
}

# Path sub-strings that are never read, written, or searched.
SENSITIVE_SEGMENTS: Final[tuple[str, ...]] = (
    "/.env",
    ".env.",
    ".ssh/",
    ".aws/",
    ".gnupg/",
    ".git-credentials",
    "id_rsa",
    "id_dsa",
    "id_ed25519",
    "credentials.json",
    "credentials.csv",
    "service-account",
    ".pem",
    ".ppk",
)

# Destructive shell command patterns that are always refused.
BASH_DENY_PATTERNS: Final[tuple[str, ...]] = (
    r"^\s*(sudo\s+)?(mkfs|mkfs\.\w+)\b",
    r"^\s*(sudo\s+)?(fdisk|parted|gdisk)\b",
    r"^\s*(sudo\s+)?dd\b.*\bof=/dev/(sd|hd|vd|nvme)",
    r"^\s*(sudo\s+)?(shutdown|poweroff|reboot|halt)\b",
    r"^\s*:\(\)\s*{",
)

# Bash command prefixes that may skip the approval prompt. Safe, read-only
# defaults; override with NANOCODE_BASH_ALLOW (comma-separated prefixes).
_DEFAULT_BASH_ALLOW: Final[tuple[str, ...]] = ("git ", "ls ", "pwd ", "echo ", "printf ")


def bash_allow_prefixes() -> tuple[str, ...]:
    """Return bash prefixes allowed to skip the approval prompt."""
    env = os.environ.get("NANOCODE_BASH_ALLOW", "").strip()
    if env:
        return tuple(p for p in env.split(",") if p.strip())
    return _DEFAULT_BASH_ALLOW

# Sub-agent safety controls.
SUBAGENT_AUTO_APPROVE: Final[bool] = (
    os.environ.get("NANOCODE_SUBAGENT_AUTO_APPROVE", "1").strip().lower() == "1"
)
SUBAGENT_READONLY: Final[bool] = (
    os.environ.get("NANOCODE_SUBAGENT_READONLY", "0").strip().lower() == "1"
)

# Recursive local memory (python_repl / recursive_query tools and result
# offloading). Set NANOCODE_RLM_ENABLED=0 to disable and fall back to plain
# tool results for A/B testing.
RLM_ENABLED: Final[bool] = (
    os.environ.get("NANOCODE_RLM_ENABLED", "1").strip().lower() == "1"
)


def require_env(name: str) -> str:
    """Return an env var or exit with a helpful message."""
    value = os.environ.get(name, "").strip()
    if not value:
        print(
            f"Error: {name} is not set. Copy .env.example to .env and fill it in.",
            file=sys.stderr,
        )
        sys.exit(1)
    return value


def validate_config() -> None:
    """Warn on obviously invalid model/URL configuration."""
    if not MODEL or not isinstance(MODEL, str) or "." not in MODEL:
        print(
            f"Warning: MODEL is missing or looks invalid: {MODEL!r}",
            file=sys.stderr,
        )
    if not BASE_URL.startswith(("http://", "https://")):
        print(
            f"Warning: BASE_URL should start with http(s)://, got {BASE_URL!r}",
            file=sys.stderr,
        )


API_KEY: Final[str] = require_env("OPENROUTER_API_KEY")
FIRECRAWL_API_KEY: Final[str] = require_env("FIRECRAWL_API_KEY")

validate_config()

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


def is_sensitive(path: str) -> bool:
    """Return True if a path should never be read, written, or searched."""
    normalized = os.path.normpath(os.path.abspath(path)).lower()
    return any(segment in normalized for segment in SENSITIVE_SEGMENTS)
