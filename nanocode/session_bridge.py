"""Optional bridge that routes shell/file operations into a task container.

TerminalBench provides the agent a ``TmuxSession`` whose ``container`` is the
Docker container running the task. This module lets nanocode's tools execute
``bash``/file operations *inside* that container (via ``container.exec_run``)
so that files the agent writes are visible to the task's test. When no session
is set, calls fall back to the host subprocess (the normal CLI path).
"""

from __future__ import annotations

import re
import shlex
import subprocess
from typing import Any

_session: Any = None  # TmuxSession
_cwd: str = ""

_CD_RE = re.compile(r"^\s*cd\s+(.+)$")
_SEP_RE = re.compile(r"\s*(?:&&|;|\||>|$)")


def set_session(session: Any) -> None:
    """Install (or clear) the active TmuxSession for the current trial."""
    global _session, _cwd
    _session = session
    _cwd = ""


def active() -> bool:
    """True when a container session has been installed."""
    return _session is not None


def _host_run(command: str, timeout: int) -> tuple[str, int]:
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result.stdout + result.stderr, result.returncode
    except subprocess.TimeoutExpired as e:
        partial = "".join(o.strip() + "\n" for o in (e.stdout, e.stderr) if o)
        return partial or f"Error: Command timed out after {timeout} seconds", 124


def _track_cwd(command: str) -> None:
    """Best-effort: follow `cd <target> && ...` so later commands stay in place."""
    global _cwd
    mm = _CD_RE.match(command)
    if not mm:
        return
    target = _SEP_RE.split(mm.group(1))[0].strip() or "~"
    res = _session.container.exec_run(
        ["bash", "-c", f"cd {target} && pwd"], workdir=_cwd or None
    )
    out = (res.output or b"").decode(errors="replace").splitlines()
    if out:
        new = out[-1].strip()
        _cwd = new if new else _cwd


def _container_run(command: str, timeout: int) -> tuple[str, int]:
    wrapped = f"timeout {int(timeout)}s {command}" if timeout else command
    kwargs: dict[str, Any] = {}
    if _cwd:
        kwargs["workdir"] = _cwd
    try:
        res = _session.container.exec_run(["bash", "-c", wrapped], **kwargs)
    except Exception as e:
        return f"Error running command in container: {e}", -1
    out = (res.output or b"").decode(errors="replace")
    # Coreutils `timeout` may be missing (e.g. alpine/macOS host); retry bare.
    if timeout and res.exit_code != 0 and "timeout: command not found" in out:
        res = _session.container.exec_run(["bash", "-c", command], **kwargs)
        out = (res.output or b"").decode(errors="replace")
    _track_cwd(command)
    return out, res.exit_code


def run_command(command: str, timeout: int = 30) -> tuple[str, int]:
    """Run a shell command, returning (output, exit_code)."""
    if not active():
        return _host_run(command, timeout)
    return _container_run(command, timeout)


def read_file(path: str) -> str:
    """Read a file in the container (or host when no session)."""
    code = f"import sys; sys.stdout.write(pathlib.Path({path!r}).read_text())"
    out, ec = run_command(f"python3 -c {shlex.quote(code)}")
    if ec != 0:
        return f"Error: File not found: {path}" if "No such file" in out else out
    return out


def write_file(path: str, content: str) -> str:
    """Write ``content`` to ``path`` (python literal avoids quoting pitfalls)."""
    code = f"import pathlib; pathlib.Path({path!r}).write_text({content!r})"
    out, ec = run_command(f"python3 -c {shlex.quote(code)}")
    if ec != 0:
        return f"Error writing file: {out}"
    return f"Wrote {path}"


def edit_file(path: str, old_string: str, new_string: str) -> str:
    """Replace an exact string in ``path`` (via python for exactness)."""
    code = (
        "import pathlib; p=pathlib.Path(%r); s=p.read_text();\n"
        "assert %r in s, 'old_string not found';\n"
        "p.write_text(s.replace(%r, %r))"
        % (path, old_string, old_string, new_string)
    )
    out, ec = run_command(f"python3 -c {shlex.quote(code)}")
    if ec != 0:
        return f"Error editing {path}: {out}"
    return f"Edited {path}"


def grep(pattern: str, root: str = ".") -> str:
    """Recursive grep in the container, mirroring GrepTool's behaviour."""
    cmd = (
        f"grep -rnE {shlex.quote(pattern)} {shlex.quote(root)} "
        r"--exclude-dir=.git --exclude-dir=node_modules 2>/dev/null"
    )
    out, ec = run_command(cmd)
    return out if ec == 0 else ("No matches found." if not out else out)