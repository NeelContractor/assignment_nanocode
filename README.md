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

## Project instructions

Add a `NANOCODE.md` file to the project root with custom instructions; it is
injected into the agent's system prompt automatically.

## License

MIT
