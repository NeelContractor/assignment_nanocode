# nanocode

A tiny terminal coding agent. Nanocode can read, write, and edit files, run shell
commands, search the web, and manage tasks — all from your terminal.

## Features

- **File tools** — read, write, and edit files with exact string replacement
- **Shell execution** — run commands with a 30s timeout; destructive commands are refused
- **Web tools** — fetch pages and search the web via [Firecrawl](https://firecrawl.dev)
- **Sub-agents** — spawn a sub-agent that inherits recent parent context
- **Task tracking** — `todo_write` keeps the agent on track for multi-step work
- **Plan mode** — toggle `/plan` to disable write tools and produce a plan first
- **Live output** — streams reasoning, tool calls, results, and a running spinner
- **Fast `grep`** — parallel search that respects `.gitignore` and skips binaries/large files
- **Caching** — file reads are cached and auto-invalidated on change
- **Model-agnostic** — works with any OpenAI-compatible model: normalizes content
  blocks, reasoning fields, legacy `function_call`, dict-shaped streams, and
  non-streaming models; degrades gracefully if a model has no tool support
- **RSI** — `/rsi` recursively improves the agent harness itself: one targeted
  harness change per iteration, score-gated, with rollback on failure
- **Autoresearch** — `/autoresearch` proposes one experiment at a time and keeps
  only verified improvements
- **Score gates** — print `NANOCODE_SCORE=<number>` from a verifier; higher
  scores win, while failed or tied candidates are rolled back
- **Recursive Language Model (RLM)** — delegates focused analysis of large
  external files to bounded, read-only child model calls via `rlm_query`
- **Workspace retrieval** — `workspace_search` ranks local files and returns
  focused excerpts relevant to the current task
- **Harbor external agent** — `nanocode.harbor_agent` runs as a Terminal Bench
  agent (requires the optional `harbor` package)

## Requirements

- Python 3.10+
- An [OpenRouter](https://openrouter.ai) API key
- A [Firecrawl](https://firecrawl.dev) API key

## Installation

```bash
git clone <your-repo-url>
cd nanocode_class
pip install -e .
pip install -e ".[dev]"   # optional, for running tests
```

## Configuration

Copy the env template and fill in your keys:

```bash
cp .env.example .env
```

| Variable | Required | Description |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | yes | Your OpenRouter API key |
| `FIRECRAWL_API_KEY` | yes | Your Firecrawl API key |
| `MODEL` | no | Model to use (default: `poolside/laguna-s-2.1:free`) |
| `BASE_URL` | no | API base URL (default: `https://openrouter.ai/api/v1`) |
| `NANOCODE_BASH_ALLOW` | no | Comma-separated bash prefixes that skip the approval prompt (default: `git, ls, pwd, echo, printf`) |
| `NANOCODE_SUBAGENT_AUTO_APPROVE` | no | `1`/`0` — allow sub-agent write tools without prompting (default `1`) |
| `NANOCODE_SUBAGENT_READONLY` | no | `1`/`0` — restrict sub-agents to read-only tools (default `0`) |

`.env` is git-ignored — never commit your keys.

## Usage

```bash
nanocode
```

Or run as a module:

```bash
python3 -m nanocode.cli
```

### Commands

| Command | Action |
| --- | --- |
| `/plan` | Toggle plan mode (write tools disabled) |
| `/reset` | Clear the conversation history |
| `/rsi <goal> \| <verify_cmd> \| [iters] \| [min_delta]` | Score-gated recursive self-improvement on the harness |
| `/autoresearch <goal> \| <verify_cmd> \| [iters] \| [min_delta]` | Score-gated propose/verify/keep/discard experiments |
| `/help` | Show available commands |
| `/quit` | Exit (same as `Ctrl+D`) |

Any other input is sent to the model as a prompt, e.g.:

```
> refactor the greeting in nanocode.py to a helper function
```

## Available tools

| Tool | Purpose | Read-only |
| --- | --- | --- |
| `read_file` | Read a file from disk | ✅ |
| `write_file` | Write/overwrite a file | |
| `edit_file` | Replace an exact string in a file | |
| `grep` | Regex-search files under a directory | ✅ |
| `bash` | Run a shell command | |
| `todo_write` | Write the task list | ✅ |
| `web_fetch` | Fetch a URL as readable text | ✅ |
| `web_search` | Search the web for results | ✅ |
| `task` | Spawn a sub-agent with a fresh context | |
| `workspace_search` | Rank files & return focused excerpts (RLM) | ✅ |
| `rlm_query` | Delegate analysis of a large file to child models | ✅ |
| `python_repl` | Inspect stored variables in a sandboxed REPL | ✅ |
| `recursive_query` | Answer questions about a stored variable | ✅ |

Write tools prompt for approval (`y/n`); safe bash prefixes skip the prompt, and
sub-agent behavior is controlled via the env vars above.

## Safety & reliability

- **Sensitive files** (`.env`, `~/.ssh`, `~/.aws`, private keys, credentials) are
  refused by `read_file`, `write_file`, `edit_file`, and skipped by `grep`.
- **Bash guardrails** — destructive commands (`rm -rf /`, `mkfs`, `dd` to block
  devices, `shutdown`, fork bombs) are blocked outright.
- **Output caps** — `bash` output is trimmed to ~100 KB and commands time out
  after 30s (partial output is preserved on timeout).
- **Context management** — old conversation history is automatically pruned to
  stay within the model's context window.
- **Transient API errors** (rate limits, 5xx, connection errors) are retried with
  exponential backoff.
- **Read caching** — repeated reads of the same file are served from a bounded
  cache, invalidated automatically when the file changes.

## Development

```bash
python3 -m pytest tests/ -q
```

The codebase is split into focused modules under `nanocode/`:

| Module | Responsibility |
| --- | --- |
| `config.py` | Environment, constants, validation |
| `models.py` | `ToolCall`, `AgentConfig`, base `Tool` |
| `tools.py` | Concrete tool implementations + registry |
| `agent.py` | Agent loop, retries, pruning, approval |
| `provider.py` | Model-agnostic response normalization |
| `cache.py` | Bounded, stat-validated read cache |
| `gitignore.py` | `.gitignore` parsing and matching |
| `ui.py` | Terminal styling, spinner, printing |
| `cli.py` | REPL entry point |
| `experiment.py` | Verification, snapshots, rollback primitives |
| `rsi.py` | Score-gated recursive self-improvement |
| `autoresearch.py` | Score-gated propose/verify/keep loop |
| `harbor_agent.py` | Harbor / Terminal-Bench external agent |
| `tbench_agent.py` | Terminal-Bench `BaseAgent` integration |
| `session_bridge.py` | Route bash/file tools into a task container |
| `repl.py` | Persistent sandboxed Python namespace |

## Project instructions

A `NANOCODE.md` file in the project root provides custom instructions; it is
injected into the agent's system prompt automatically.

## Self-improvement

Both loops are score-gated: print `NANOCODE_SCORE=<number>` from the verifier
(clean exit required) and higher scores win. Failed or non-improving candidates
are rolled back to a snapshot; each run is logged with its hypothesis, output,
scores, changed files, and keep/discard decisions.

Basic example (`/rsi`, compiled from any python directly for a quick check):

```
/rsi improve agent reliability | python -c "import glob, py_compile; [py_compile.compile(p, doraise=True) for p in glob.glob('*.py')]" && echo NANOCODE_SCORE=10 | 1
```

One autoresearch experiment (this rolls back because the score does not
improve over the baseline):

```
/autoresearch improve code quality | python -c "import glob, py_compile; [py_compile.compile(p, doraise=True) for p in glob.glob('*.py')]" && echo NANOCODE_SCORE=50 | 1
```

- `/rsi` only edits the allowed harness files (`nanocode/agent.py`, `tools.py`,
  `cli.py`, `config.py`, `harbor_agent.py`, and `NANOCODE.md`).
- `/autoresearch` proposes one experiment at a time over the whole workspace.
- Logs are written to `rsi_logs/` and `autoresearch_logs/` (git-ignored).

## License

MIT
