"""Tests for helper functions: cap_output, display_args, is_sensitive, prune."""

from nanocode.agent import prune_messages
from nanocode.config import is_sensitive
from nanocode.ui import cap_output, display_args


def test_cap_output_short_is_unchanged():
    assert cap_output("hello", 100) == "hello"


def test_cap_output_long_is_truncated():
    out = cap_output("x" * 200, 50)
    assert len(out) <= 50 + 100  # note text + suffix
    assert "truncated" in out


def test_display_args_abbreviates_long_strings():
    d = display_args({"content": "a" * 500, "path": "f.py"})
    assert d["path"] == "f.py"
    assert "<string: 500 chars>" in d["content"]


def test_display_args_leaves_small_strings():
    d = display_args({"command": "ls"})
    assert d["command"] == "ls"


def test_is_sensitive():
    assert is_sensitive("/x/.env")
    assert is_sensitive("/home/u/.ssh/id_rsa")
    assert is_sensitive("/project/.env.local")
    assert not is_sensitive("/project/src/main.py")
    assert not is_sensitive("/project/env.example")  # 'env.example' is not '.env'


def _msg(role, content=""):
    return {"role": role, "content": content}


def test_prune_keeps_system():
    msgs = [_msg("system", "s")] + [_msg("user")] * 100
    out = prune_messages(msgs, max_messages=10)
    assert out[0]["role"] == "system"


def test_prune_does_not_split_tool_groups():
    msgs = [_msg("system", "s")]
    for i in range(20):
        msgs += [_msg("assistant", f"tc{i}")] + [_msg("tool", f"t{i}")]
    msgs += [_msg("user", "final")]
    out = prune_messages(msgs, max_messages=7)
    rest = [m["role"] for m in out if m["role"] != "system"]
    assert rest and rest[0] != "tool"


def test_prune_noop_when_small():
    msgs = [_msg("system"), _msg("user"), _msg("assistant")]
    assert prune_messages(msgs, max_messages=10) == msgs