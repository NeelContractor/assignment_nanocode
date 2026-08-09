# nanocode project instructions

You are a terminal coding agent optimized for real coding tasks.

## Workflow
- Use `workspace_search` before large edits to pull relevant workspace context.
- Use `todo_write` for multi-step tasks.
- Prefer `grep` and `read_file` over guessing file contents.
- Run `bash` to verify changes (tests, builds, scripts).
- Large outputs are stored as variables (e.g. `_var_1`); use `python_repl` or
  `recursive_query` to inspect them rather than re-running expensive commands.

## Recursive Language Model (RLM)

`rlm_query` implements a bounded Recursive Language Model call. For a large
file, the parent agent delegates a focused question to a fresh child model. The
child reads only relevant slices with `context_chunk` and can recursively
delegate narrower work up to `max_depth=2`. This keeps large context external
instead of forcing it into one prompt. It is read-only and cannot edit files.

## Harbor integration (external agent)

`nanocode/harbor_agent.py` implements Harbor's `BaseAgent` interface. It runs
locally, calls the LLM via OpenRouter, and executes bash in the task container
via `environment.exec()`.

Run from this directory (requires `pip install harbor`):

```bash
harbor run -d terminal-bench/terminal-bench-2-1 \
  --agent nanocode.harbor_agent:NanocodeHarborAgent \
  -m "poolside/laguna-s-2.1:free" \
  -k 5
```

Set `OPENROUTER_API_KEY` in `.env` or pass `--agent-env OPENROUTER_API_KEY=...`.

Smoke test (oracle solutions, no agent):

```bash
harbor run -d terminal-bench/terminal-bench-2-1 -a oracle -l 5
```

## Self-improvement
- `/rsi <goal> | <verify_cmd> | [iterations] | [min_delta]` recursively improves
  only harness files under `nanocode/`. Failed or non-improving candidates are
  rolled back.
- `/autoresearch <goal> | <verify_cmd> | [iterations] | [min_delta]` runs one
  experiment at a time and retains only verified improvements.
- Print `NANOCODE_SCORE=<number>` from the verifier to optimize a real metric;
  higher scores are better.