"""Tests for tool implementations."""

import pathlib
import tempfile
from unittest import mock

from nanocode import repl, tools
from nanocode.cache import clear_cache
from nanocode.models import Tool


def _tmpdir() -> pathlib.Path:
    return pathlib.Path(tempfile.mkdtemp())


def test_parameters_are_not_shared():
    a = tools.ReadFileTool()
    b = tools.ReadFileTool()
    b.parameters["properties"]["path"]["description"] = "changed"
    assert a.parameters["properties"]["path"]["description"] != "changed"


def test_all_tools_have_unique_names():
    names = [t.name for t in tools.get_all_tools()]
    assert len(names) == len(set(names))


def test_tool_is_schemaable():
    t = tools.ReadFileTool()
    schema = t.to_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "read_file"
    assert "parameters" in schema["function"]


def test_read_write_edit_roundtrip():
    clear_cache()
    d = _tmpdir()
    p = d / "f.txt"
    assert "Wrote" in tools.WriteFileTool().execute({"path": str(p), "content": "hello"})
    out = tools.ReadFileTool().execute({"path": str(p)})
    assert out == "hello"
    assert "Edited" in tools.EditFileTool().execute(
        {"path": str(p), "old_string": "hello", "new_string": "goodbye"}
    )
    assert p.read_text() == "goodbye"


def test_read_file_missing():
    assert "not found" in tools.ReadFileTool().execute({"path": "/nope/missing.file"})


def test_edit_not_found_string():
    d = _tmpdir()
    p = d / "f.txt"
    p.write_text("abc")
    out = tools.EditFileTool().execute(
        {"path": str(p), "old_string": "zzz", "new_string": "xyz"}
    )
    assert "not found" in out


def test_sensitive_files_refused():
    assert "Refusing" in tools.ReadFileTool().execute({"path": "/x/.env"})
    assert "Refusing" in tools.WriteFileTool().execute(
        {"path": "/x/.env", "content": "x"}
    )
    assert "Refusing" in tools.EditFileTool().execute(
        {"path": "/x/.env", "old_string": "a", "new_string": "b"}
    )


def test_bash_basic_and_cap():
    out = tools.BashTool().execute({"command": "echo hi"})
    assert "hi" in out
    # Oversized output is offloaded into the REPL namespace.
    repl.clear()
    big = tools.BashTool().execute(
        {"command": 'python3 -c "print(\'x\'*1000000)"'}
    )
    assert "stored as" in big
    assert len(big) < 500
    # The MAX_BASH_OUTPUT truncation still acts as a hard cap when offload
    # would not trigger (e.g. threshold raised above the cap).
    with mock.patch.object(tools, "OFFLOAD_THRESHOLD_CHARS", 1 << 60):
        truncated = tools.BashTool().execute(
            {"command": 'python3 -c "print(\'x\'*1000000)"'}
        )
    assert "truncated" in truncated
    assert len(truncated) < tools.MAX_BASH_OUTPUT + 100


def test_bash_denies_destructive_commands():
    for cmd in ["rm -rf /", "sudo rm -r -- /", "mkfs.ext4 /dev/sda", "dd if=/dev/zero of=/dev/sda"]:
        out = tools.BashTool().execute({"command": cmd})
        assert "blocked" in out, cmd


def test_bash_echo_rm_argument_is_not_blocked():
    # `echo rm -rf /` just prints text; only a real `rm` invocation is denied.
    out = tools.BashTool().execute({"command": "echo rm -rf /"})
    assert "blocked" not in out
    assert tools.BashTool.is_denied("echo x && rm -rf /")
    assert tools.BashTool.is_denied("rm -rf /")


def test_bash_auto_approved():
    assert tools.BashTool.is_auto_approved("git status")
    assert not tools.BashTool.is_auto_approved("random command")


def test_grep_finds_and_skips_binary_and_caps():
    d = _tmpdir()
    proj = d / "proj"
    proj.mkdir()
    (proj / "a.py").write_text("def foo(): pass\nmatch_here = 1\n")
    (proj / "bin.dat").write_bytes(b"\x00\x01match_here\x00")
    (proj / "match.txt").write_text("match_here\n")
    out = tools.GrepTool().execute({"pattern": "match_here", "path": str(proj)})
    assert "a.py" in out
    assert "bin.dat" not in out
    assert "match.txt" in out


def test_grep_respects_gitignore():
    d = _tmpdir()
    proj = d / "proj"
    proj.mkdir()
    (proj / ".gitignore").write_text("ignore.log\n")
    (proj / "keep.log").write_text("needle\n")
    (proj / "ignore.log").write_text("needle\n")
    out = tools.GrepTool().execute({"pattern": "needle", "path": str(proj)})
    assert "keep.log" in out
    assert "ignore.log" not in out


def test_todo_write():
    out = tools.TodoWriteTool().execute(
        {"items": [{"content": "task", "status": "in_progress"}]}
    )
    assert "[~] task" in out


def test_workspace_search_ranks_relevant_files(tmp_path):
    (tmp_path / "greeting.py").write_text("def hello(name): return 'hi ' + name\n")
    (tmp_path / "unrelated.py").write_text("x = 1\n")
    old = pathlib.Path.cwd()
    try:
        import os

        os.chdir(tmp_path)
        out = tools.WorkspaceSearchTool().execute({"query": "hello"})
    finally:
        os.chdir(old)
    assert "greeting.py" in out
    assert "unrelated.py" not in out


def test_workspace_search_empty_query():
    out = tools.WorkspaceSearchTool().execute({"query": ""})
    assert "query must not be empty" in out