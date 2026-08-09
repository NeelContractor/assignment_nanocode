"""Concrete tool implementations."""

from __future__ import annotations

import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import requests

from . import repl
from .agent import (
    create_completion,
    current_context,
    get_system_prompt,
    parse_tool_calls,
    run_agent,
)
from .cache import invalidate_cache, read_text_cached
from .config import (
    BASH_DENY_PATTERNS,
    BASH_TIMEOUT,
    FIRECRAWL_API_KEY,
    IGNORED_DIRS,
    MAX_BASH_OUTPUT,
    MAX_GREP_FILE_SIZE,
    MAX_GREP_RESULTS,
    MAX_WEB_CONTENT_LENGTH,
    OFFLOAD_THRESHOLD_CHARS,
    RLM_ENABLED,
    SUBAGENT_AUTO_APPROVE,
    SUBAGENT_READONLY,
    WEB_TIMEOUT,
    bash_allow_prefixes,
    is_sensitive,
)
from .gitignore import is_ignored, load_gitignore_rules
from .models import AgentConfig, Tool
from . import session_bridge


class WorkspaceSearchTool(Tool):
    """Rank and retrieve relevant workspace context for the current task."""

    name = "workspace_search"
    description = (
        "Rank relevant workspace files and return focused excerpts for the current task."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query for retrieval."},
        },
        "required": ["query"],
    }
    is_read_only = True

    _ignored = IGNORED_DIRS | {"rsi_logs", "autoresearch_logs", "runs", "jobs"}
    _extensions = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg"}

    def execute(self, args: dict[str, Any]) -> str:
        raw_query = args["query"].strip()
        terms = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{1,}", raw_query.lower()))
        if not terms:
            return "Error: query must not be empty."

        matches: list[tuple[float, str, str]] = []
        for dirpath, dirnames, filenames in os.walk("."):
            dirnames[:] = [name for name in dirnames if name not in self._ignored]
            for filename in filenames:
                if filename.startswith("."):
                    continue
                filepath = os.path.join(dirpath, filename)
                ext = os.path.splitext(filename)[1].lower()
                if ext not in self._extensions or is_sensitive(filepath):
                    continue
                try:
                    with open(filepath, encoding="utf-8") as f:
                        text = f.read(250_000)
                except (UnicodeDecodeError, OSError):
                    continue

                lower_text = text.lower()
                term_hits = sum(lower_text.count(term) for term in terms)
                filename_hits = sum(term in filepath.lower() for term in terms)
                phrase_bonus = 8 if raw_query.lower() in lower_text else 0
                score = term_hits + (filename_hits * 4) + phrase_bonus
                if score:
                    first_term = next(
                        (term for term in terms if term in lower_text), ""
                    )
                    start = lower_text.index(first_term) if first_term else 0
                    snippet = text[
                        max(0, start - 240) : min(len(text), start + 900)
                    ].strip()
                    matches.append((float(score), filepath, snippet))

        if not matches:
            return "No relevant workspace context found."

        matches.sort(key=lambda item: (-item[0], item[1]))
        output_lines = [f"Workspace context for: {raw_query}"]
        for score, filepath, snippet in matches[:5]:
            output_lines.append(
                f"\n[score {score:g}] FILE: {filepath}\n{snippet}"
            )
        return "\n".join(output_lines)


class ContextChunkTool(Tool):
    """Read a bounded slice of the external context used by an RLM child."""

    name = "context_chunk"
    description = (
        "Read a character range from the RLM context file without loading the whole file."
    )
    is_read_only = True
    parameters = {
        "type": "object",
        "properties": {
            "start": {"type": "integer", "default": 0},
            "length": {"type": "integer", "default": 12000},
        },
    }

    def __init__(self, context_path: str):
        super().__init__()
        self.context_path = context_path

    def execute(self, args: dict[str, Any]) -> str:
        try:
            start = max(0, int(args.get("start", 0)))
            length = min(20_000, max(1, int(args.get("length", 12_000))))
            with open(self.context_path, encoding="utf-8") as file:
                file.seek(start)
                chunk = file.read(length)
            return f"Context range {start}:{start + len(chunk)} of {self.context_path}\n{chunk}"
        except Exception as exc:
            return f"Error reading RLM context: {exc}"


class RecursiveLanguageModelTool(Tool):
    """A bounded Recursive Language Model call over external file context."""

    name = "rlm_query"
    description = (
        "Recursive Language Model: delegate analysis of a large context file to a "
        "fresh model. The child can inspect slices with context_chunk and recursively "
        "delegate focused subtasks. Read-only; bounded by max_depth."
    )
    is_read_only = True
    parameters = {
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "Focused question for the child model."},
            "context_path": {"type": "string", "description": "Path to the large text/code file to analyze."},
            "max_depth": {"type": "integer", "default": 1, "description": "Maximum recursive depth (0-2)."},
        },
        "required": ["task", "context_path"],
    }

    def __init__(self, depth: int = 0):
        super().__init__()
        self.depth = depth

    def execute(self, args: dict[str, Any]) -> str:
        max_depth = min(2, max(0, int(args.get("max_depth", 1))))
        if self.depth >= max_depth:
            return (
                f"RLM recursion limit reached at depth {self.depth}. "
                "Analyze the available context yourself."
            )
        context_path = args["context_path"]
        if not os.path.isfile(context_path):
            return f"Error: RLM context file not found: {context_path}"
        child_tools: list[Tool] = [
            ContextChunkTool(context_path),
            ReadFileTool(),
            GrepTool(),
        ]
        if self.depth + 1 < max_depth:
            child_tools.append(RecursiveLanguageModelTool(self.depth + 1))
        prompt = (
            f"RLM depth {self.depth + 1}/{max_depth}. Task: {args['task']}\n"
            f"The full context is external at {context_path}; do not load it all. "
            "Use context_chunk to inspect relevant ranges, then return a concise "
            "evidence-based answer. You may recursively call rlm_query only for a "
            "narrower subquestion."
        )
        from .agent import run_agent

        return run_agent(
            [
                {"role": "system", "content": get_system_prompt()},
                {"role": "user", "content": prompt},
            ],
            child_tools,
            config=AgentConfig(auto_approve=False, max_iterations=10),
        )


def write_text(path: str, content: str) -> None:
    """Write UTF-8 text to a file, creating or overwriting it."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    invalidate_cache(path)


def firecrawl_post(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    """POST a payload to the Firecrawl API and return the parsed JSON."""
    response = requests.post(
        f"https://api.firecrawl.dev{endpoint}",
        headers={"Authorization": f"Bearer {FIRECRAWL_API_KEY}"},
        json=payload,
        timeout=WEB_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def _maybe_offload(text: str) -> str | None:
    """Store oversized output in the REPL namespace.

    Returns the offload message when ``text`` exceeds the threshold, else
    ``None`` so the caller can return the full result. No-ops when RLM is
    disabled (``NANOCODE_RLM_ENABLED=0``), falling back to plain results.
    """
    if not RLM_ENABLED or len(text) <= OFFLOAD_THRESHOLD_CHARS:
        return None
    var_name = repl.store(text)
    return (
        f"Output is {len(text)} chars, stored as {var_name}. "
        f"Use python_repl to filter/inspect it, or recursive_query to ask "
        f"a question about it, rather than reading it in full."
    )


class ReadFileTool(Tool):
    """Read a file from disk."""

    name = "read_file"
    description = "Read a file from disk and return its contents."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to read."},
        },
        "required": ["path"],
    }
    is_read_only = True

    def execute(self, args: dict[str, Any]) -> str:
        path = args["path"]
        if is_sensitive(path):
            return f"Error: Refusing to read sensitive file: {path}"
        if session_bridge.active():
            return session_bridge.read_file(path)
        try:
            return read_text_cached(path)
        except FileNotFoundError:
            return f"Error: File not found: {path}"
        except PermissionError:
            return f"Error: Permission denied: {path}"
        except Exception as e:
            return f"Error reading file: {e}"


class WriteFileTool(Tool):
    """Write content to a file."""

    name = "write_file"
    description = "Write content to a file, creating or overwriting it."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to write."},
            "content": {"type": "string", "description": "Content to write."},
        },
        "required": ["path", "content"],
    }
    is_read_only = False

    def execute(self, args: dict[str, Any]) -> str:
        path = args["path"]
        if is_sensitive(path):
            return f"Error: Refusing to write sensitive file: {path}"
        if session_bridge.active():
            return session_bridge.write_file(path, args["content"])
        try:
            write_text(path, args["content"])
            return f"Wrote {path}"
        except Exception as e:
            return f"Error writing file: {e}"


class EditFileTool(Tool):
    """Replace an exact string in a file."""

    name = "edit_file"
    description = "Replace an exact string in a file with a new string."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to edit."},
            "old_string": {"type": "string", "description": "Exact string to replace."},
            "new_string": {"type": "string", "description": "Replacement string."},
        },
        "required": ["path", "old_string", "new_string"],
    }
    is_read_only = False

    def execute(self, args: dict[str, Any]) -> str:
        path = args["path"]
        if is_sensitive(path):
            return f"Error: Refusing to edit sensitive file: {path}"
        if session_bridge.active():
            return session_bridge.edit_file(
                path, args["old_string"], args["new_string"]
            )
        try:
            with open(path, encoding="utf-8") as f:
                content = f.read()
        except FileNotFoundError:
            return f"Error: File not found: {path}"
        except Exception as e:
            return f"Error editing file: {e}"

        if args["old_string"] not in content:
            return f"Error: old_string not found in {path}"

        try:
            write_text(path, content.replace(args["old_string"], args["new_string"]))
        except Exception as e:
            return f"Error editing file: {e}"

        return f"Edited {path}"


class GrepTool(Tool):
    """Search files under a directory for lines matching a regex."""

    name = "grep"
    description = (
        "Search files under a directory for lines matching a regex. "
        "Skips .git, node_modules, build artifacts, and .gitignore'd files."
    )
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regex to search for."},
            "path": {
                "type": "string",
                "description": "Directory to search in.",
                "default": ".",
            },
        },
        "required": ["pattern"],
    }
    is_read_only = True

    @staticmethod
    def _scan_file(filepath: str, regex: re.Pattern[str]) -> list[str]:
        try:
            if os.path.getsize(filepath) > MAX_GREP_FILE_SIZE:
                return []
            with open(filepath, encoding="utf-8", errors="ignore") as f:
                hits: list[str] = []
                for lineno, line in enumerate(f, 1):
                    if lineno == 1 and "\x00" in line:
                        return []  # binary file
                    if regex.search(line):
                        hits.append(f"{filepath}:{lineno}: {line.rstrip()}")
                return hits
        except OSError:
            return []

    def execute(self, args: dict[str, Any]) -> str:
        if session_bridge.active():
            root = args.get("path", ".")
            result = session_bridge.grep(args["pattern"], root)
            if result != "No matches found.":
                lines = result.splitlines()
                if len(lines) > MAX_GREP_RESULTS:
                    result = "\n".join(lines[:MAX_GREP_RESULTS])
            return _maybe_offload(result) or result
        try:
            regex = re.compile(args["pattern"])
        except re.error as e:
            return f"Error: Invalid regex pattern: {e}"

        root = args.get("path", ".")
        rules = load_gitignore_rules(root)

        files: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d
                for d in dirnames
                if d not in IGNORED_DIRS
                and not is_ignored(
                    os.path.relpath(os.path.join(dirpath, d), root), rules
                )
            ]
            for name in filenames:
                filepath = os.path.join(dirpath, name)
                if is_sensitive(filepath):
                    continue
                rel = os.path.relpath(filepath, root)
                if is_ignored(rel, rules):
                    continue
                files.append(filepath)

        matches: list[str] = []
        workers = min(32, (os.cpu_count() or 1) + 4)
        executor = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = [executor.submit(GrepTool._scan_file, fp, regex) for fp in files]
            for future in as_completed(futures):
                try:
                    matches.extend(future.result())
                except Exception:
                    continue
                if len(matches) >= MAX_GREP_RESULTS:
                    break
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        matches.sort()
        matches = matches[:MAX_GREP_RESULTS]
        result = "\n".join(matches) if matches else "No matches found."
        return _maybe_offload(result) or result


class BashTool(Tool):
    """Run a shell command."""

    name = "bash"
    description = (
        "Run a shell command and return its output. Destructive commands "
        "(rm -rf /, mkfs, dd to block devices, etc.) are refused."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to run."},
        },
        "required": ["command"],
    }
    is_read_only = False

    _deny_regexes = tuple(re.compile(p) for p in BASH_DENY_PATTERNS)

    @classmethod
    def is_denied(cls, command: str) -> bool:
        """Return True if a command matches a destructive pattern."""
        if any(r.search(command) for r in cls._deny_regexes):
            return True
        # Structural check: a recursive `rm` targeting the filesystem root.
        # Split on shell separators so `rm` inside `echo`/`printf` arguments is
        # not mistaken for an actual invocation.
        for segment in re.split(r"\s*(?:;|&&|\|\||\s*\|\s*)\s*", command.strip()):
            tokens = segment.split()
            if not tokens:
                continue
            if tokens[0] == "sudo":
                tokens = tokens[1:]
            if not tokens or tokens[0] != "rm":
                continue
            flags = [t for t in tokens[1:] if t.startswith("-")]
            has_recursive = any("r" in f.lstrip("-") for f in flags)
            targets = [
                t for t in tokens[1:] if not t.startswith("-")
            ]
            target_root = any(
                t == "/"
                or t.startswith("/*")
                or t == "--no-preserve-root"
                for t in targets
            )
            if has_recursive and target_root:
                return True
        return False

    @classmethod
    def is_auto_approved(cls, command: str) -> bool:
        """Return True if the command is on the auto-approve prefix list."""
        return any(
            command.strip().startswith(prefix) for prefix in bash_allow_prefixes()
        )

    def execute(self, args: dict[str, Any]) -> str:
        command = args["command"]
        if self.is_denied(command):
            return (
                f"Error: Command blocked: matches a destructive pattern: "
                f"{command!r}"
            )

        if session_bridge.active():
            output, ec = session_bridge.run_command(command, timeout=BASH_TIMEOUT)
            if ec == 124:
                return (
                    f"Error: Command timed out after {BASH_TIMEOUT} seconds\n"
                    f"Partial output:\n{output}"
                )
            offload = _maybe_offload(output)
            if offload:
                return offload
            return output[:MAX_BASH_OUTPUT] if len(output) > MAX_BASH_OUTPUT else output

        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=BASH_TIMEOUT,
            )
            output = result.stdout + result.stderr
            offload = _maybe_offload(output)
            if offload:
                return offload
            if len(output) > MAX_BASH_OUTPUT:
                half = MAX_BASH_OUTPUT // 2
                return (
                    f"{output[:half]}\n... [truncated {len(output) - MAX_BASH_OUTPUT} chars] ...\n{output[-half:]}"
                )
            return output
        except subprocess.TimeoutExpired as e:
            partial = "".join(
                out.strip() + "\n"
                for out in (e.stdout, e.stderr)
                if out
            )
            if partial:
                return (
                    f"Error: Command timed out after {BASH_TIMEOUT} seconds\n"
                    f"Partial output:\n{partial}"
                )
            return f"Error: Command timed out after {BASH_TIMEOUT} seconds"
        except Exception as e:
            return f"Error running command: {e}"


class TodoWriteTool(Tool):
    """Manage task lists."""

    name = "todo_write"
    description = "Write the current task list. Replaces the whole list each call."
    parameters = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "done"],
                        },
                    },
                    "required": ["content", "status"],
                },
            },
        },
        "required": ["items"],
    }
    is_read_only = True

    def __init__(self) -> None:
        super().__init__()
        self.items: list[dict[str, str]] = []

    def execute(self, args: dict[str, Any]) -> str:
        self.items = args["items"]
        marks = {"pending": " ", "in_progress": "~", "done": "x"}
        return "\n".join(
            f"[{marks[item['status']]}] {item['content']}" for item in self.items
        )


class WebFetchTool(Tool):
    """Fetch a URL and return its content."""

    name = "web_fetch"
    description = "Fetch a URL and return its content as readable text."
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL to fetch."},
        },
        "required": ["url"],
    }
    is_read_only = True

    def execute(self, args: dict[str, Any]) -> str:
        try:
            data = firecrawl_post(
                "/v1/scrape", {"url": args["url"], "formats": ["markdown"]}
            )
            markdown = data["data"]["markdown"]
            offload = _maybe_offload(markdown)
            if offload:
                return offload
            return markdown[:MAX_WEB_CONTENT_LENGTH]
        except (requests.RequestException, ValueError) as e:
            return f"Error fetching URL: {e}"
        except (KeyError, IndexError) as e:
            return f"Error parsing response: {e}"


class WebSearchTool(Tool):
    """Search the web for information."""

    name = "web_search"
    description = (
        "Search the web and return the top results (title, URL, description)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query."},
        },
        "required": ["query"],
    }
    is_read_only = True

    def execute(self, args: dict[str, Any]) -> str:
        try:
            data = firecrawl_post(
                "/v2/search",
                {"query": args["query"], "limit": 5, "sources": ["web"]},
            )
            results = data["data"]["web"]
            return "\n\n".join(
                f"{r['title']}\n{r['url']}\n{r.get('description', '')}"
                for r in results
            )
        except (requests.RequestException, ValueError) as e:
            return f"Error searching web: {e}"
        except (KeyError, IndexError) as e:
            return f"Error parsing search results: {e}"


class SpawnAgentTool(Tool):
    """Spawn a sub-agent with a fresh context."""

    name = "task"
    description = (
        "Spawn a sub-agent with a fresh context to do a task; returns its final answer."
    )
    parameters = {
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": "Short description of the task.",
            },
            "prompt": {
                "type": "string",
                "description": "Full instructions for the sub-agent.",
            },
        },
        "required": ["description", "prompt"],
    }
    is_read_only = False

    def execute(self, args: dict[str, Any]) -> str:
        if SUBAGENT_READONLY:
            sub_tools = [
                t for t in get_all_tools() if t.name != self.name and t.is_read_only
            ]
        else:
            sub_tools = [t for t in get_all_tools() if t.name != self.name]

        sub_messages: list[dict[str, Any]] = [
            {"role": "system", "content": get_system_prompt()}
        ]

        # Give the sub-agent a window of the parent's conversation.
        parent_tail = [m for m in current_context.get() if m.get("role") != "system"][
            -6:
        ]
        if parent_tail:
            context = "\n".join(
                f"[{m['role']}] {str(m.get('content', ''))[:2000]}"
                for m in parent_tail
            )
            sub_messages.append(
                {
                    "role": "system",
                    "content": (
                        "Parent conversation context (recent messages):\n" + context
                    ),
                }
            )

        sub_messages.append({"role": "user", "content": args["prompt"]})
        return run_agent(
            sub_messages,
            sub_tools,
            config=AgentConfig(auto_approve=SUBAGENT_AUTO_APPROVE),
        )


class PythonReplTool(Tool):
    """Run Python code against the in-memory REPL namespace."""

    name = "python_repl"
    description = (
        "Run Python code against the in-memory REPL namespace. Stored "
        "variables (e.g. _var_1, _var_2) are available as locals. Use this "
        "to filter, inspect, or transform large stored values without "
        "pulling them fully into context. Bindings written inside the code "
        "persist for later calls. The environment is sandboxed: no file "
        "system, process, or import access."
    )
    parameters = {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python code to execute against the namespace.",
            },
        },
        "required": ["code"],
    }
    is_read_only = True

    def execute(self, args: dict[str, Any]) -> str:
        return repl.run_code(args["code"])


class RecursiveQueryTool(Tool):
    """Answer a question about a stored variable via a sub-LLM call."""

    name = "recursive_query"
    description = (
        "Answer a natural-language question about a stored REPL variable "
        "(e.g. _var_1) by passing just that data to the model. Use this to "
        "extract information from large values without reading them all into "
        "context."
    )
    parameters = {
        "type": "object",
        "properties": {
            "variable": {
                "type": "string",
                "description": "Name of the stored variable to query.",
            },
            "question": {
                "type": "string",
                "description": "Natural-language question about the data.",
            },
        },
        "required": ["variable", "question"],
    }
    is_read_only = True

    def execute(self, args: dict[str, Any]) -> str:
        value = repl.get(args["variable"])
        if value is None:
            return f"Error: variable {args['variable']!r} not found in the REPL namespace."

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": "Answer the question using only the provided data.",
            },
            {
                "role": "user",
                "content": f"Data:\n{value}\n\nQuestion: {args['question']}",
            },
        ]

        stream = create_completion(messages, [])
        if stream is None:
            return "Error: no response from the model."
        reply, _, _ = parse_tool_calls(stream)
        return reply or "(no answer)"


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------
_all_tools: list[Tool] | None = None


def get_all_tools() -> list[Tool]:
    """Return all available tools (cached after first call)."""
    global _all_tools
    if _all_tools is None:
        _all_tools = [
            ReadFileTool(),
            WriteFileTool(),
            EditFileTool(),
            GrepTool(),
            BashTool(),
            TodoWriteTool(),
            WebFetchTool(),
            WebSearchTool(),
            SpawnAgentTool(),
        ]
        if RLM_ENABLED:
            _all_tools += [
                PythonReplTool(),
                RecursiveQueryTool(),
                WorkspaceSearchTool(),
                RecursiveLanguageModelTool(),
            ]
    return _all_tools
