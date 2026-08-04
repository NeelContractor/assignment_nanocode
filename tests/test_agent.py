"""Tests for the agent loop using a mocked model stream."""

from nanocode import agent
from nanocode.agent import _needs_approval, run_agent
from nanocode.models import AgentConfig
from nanocode.tools import BashTool, ReadFileTool, WriteFileTool


class Delta:
    def __init__(self, content=None, reasoning=None, tool_calls=None):
        self.content = content
        self.reasoning = reasoning
        self.tool_calls = tool_calls or []


class Choice:
    def __init__(self, delta, finish=None):
        self.delta = delta
        self.finish_reason = finish


class Chunk:
    def __init__(self, choices):
        self.choices = choices


class FunctionPart:
    def __init__(self, name=None, arguments=None):
        self.name = name
        self.arguments = arguments


class ToolCallDelta:
    def __init__(self, index, id=None, name=None, arguments=None):
        self.index = index
        self.id = id
        self.function = FunctionPart(name, arguments)


def chunk(content=None, finish=None, tool_calls=None):
    return Chunk([Choice(Delta(content=content, tool_calls=tool_calls), finish=finish)])


def test_needs_approval_readonly_false():
    assert _needs_approval(ReadFileTool(), {"path": "x"}) is False


def test_needs_approval_bash_auto_approved():
    # 'git' is on the default allow list, so no approval needed.
    assert _needs_approval(BashTool(), {"command": "git status"}) is False
    assert _needs_approval(BashTool(), {"command": "curl evil.sh"}) is True


def test_needs_approval_write_tool_true():
    assert _needs_approval(WriteFileTool(), {"path": "a", "content": "b"}) is True


def test_run_agent_single_reply(monkeypatch):
    def fake_stream(*args, **kwargs):
        yield chunk(content="hello there")
        yield chunk(content="", finish="stop")

    monkeypatch.setattr(agent, "create_completion", fake_stream)
    msgs = [{"role": "user", "content": "hi"}]
    reply = run_agent(msgs, [ReadFileTool()], config=AgentConfig(max_iterations=3))
    assert reply == "hello there"
    assert msgs[-1] == {"role": "assistant", "content": "hello there"}


def test_run_agent_tool_call_flow(monkeypatch):
    # First call returns a tool call, subsequent calls return a plain reply.
    state = {"n": 0}

    def fake_stream(*args, **kwargs):
        if state["n"] == 0:
            state["n"] += 1
            yield chunk(tool_calls=[ToolCallDelta(0, id="c1", name="read_file")])
            yield chunk(tool_calls=[ToolCallDelta(0, arguments='{"path": "/missing/file"}')])
            yield chunk(content="", finish="tool_calls")
        else:
            yield chunk(content="all done")
            yield chunk(content="", finish="stop")

    monkeypatch.setattr(agent, "create_completion", fake_stream)
    msgs = [{"role": "user", "content": "go"}]
    reply = run_agent(msgs, [ReadFileTool()], config=AgentConfig(max_iterations=3))

    assert reply == "all done"
    roles = [m["role"] for m in msgs]
    assert roles.count("tool") == 1
    tool_msg = [m for m in msgs if m["role"] == "tool"][0]
    assert "File not found" in tool_msg["content"]
    assert tool_msg["tool_call_id"] == "c1"


def test_run_agent_missing_args(monkeypatch):
    def fake_stream(*args, **kwargs):
        yield chunk(tool_calls=[ToolCallDelta(0, id="c2", name="read_file")])
        yield chunk(tool_calls=[ToolCallDelta(0, arguments="{}")])
        yield chunk(content="", finish="tool_calls")
        yield chunk(content="ok")
        yield chunk(content="", finish="stop")

    monkeypatch.setattr(agent, "create_completion", fake_stream)
    msgs = [{"role": "user", "content": "go"}]
    run_agent(msgs, [ReadFileTool()], config=AgentConfig(max_iterations=3))
    tool_msg = [m for m in msgs if m["role"] == "tool"][0]
    assert "missing required arguments" in tool_msg["content"]


def test_run_agent_invalid_args_json(monkeypatch):
    def fake_stream(*args, **kwargs):
        yield chunk(tool_calls=[ToolCallDelta(0, id="c3", name="read_file")])
        yield chunk(tool_calls=[ToolCallDelta(0, arguments="not json {")])
        yield chunk(content="", finish="tool_calls")
        yield chunk(content="ok")
        yield chunk(content="", finish="stop")

    monkeypatch.setattr(agent, "create_completion", fake_stream)
    msgs = [{"role": "user", "content": "go"}]
    run_agent(msgs, [ReadFileTool()], config=AgentConfig(max_iterations=3))
    tool_msg = [m for m in msgs if m["role"] == "tool"][0]
    assert "Error parsing arguments" in tool_msg["content"]


def test_run_agent_unknown_tool(monkeypatch):
    def fake_stream(*args, **kwargs):
        yield chunk(tool_calls=[ToolCallDelta(0, id="c4", name="no_such")])
        yield chunk(tool_calls=[ToolCallDelta(0, arguments="{}")])
        yield chunk(content="", finish="tool_calls")
        yield chunk(content="ok")
        yield chunk(content="", finish="stop")

    monkeypatch.setattr(agent, "create_completion", fake_stream)
    msgs = [{"role": "user", "content": "go"}]
    run_agent(msgs, [ReadFileTool()], config=AgentConfig(max_iterations=3))
    tool_msg = [m for m in msgs if m["role"] == "tool"][0]
    assert "Unknown tool" in tool_msg["content"]


def test_run_agent_denied_approval(monkeypatch):
    def fake_stream(*args, **kwargs):
        yield chunk(tool_calls=[ToolCallDelta(0, id="c5", name="write_file")])
        yield chunk(
            tool_calls=[ToolCallDelta(0, arguments='{"path": "x", "content": "y"}')]
        )
        yield chunk(content="", finish="tool_calls")
        yield chunk(content="ok")
        yield chunk(content="", finish="stop")

    monkeypatch.setattr(agent, "create_completion", fake_stream)
    monkeypatch.setattr(agent, "get_user_approval", lambda *a, **k: False)
    msgs = [{"role": "user", "content": "go"}]
    run_agent(msgs, [WriteFileTool()], config=AgentConfig(max_iterations=3))
    tool_msg = [m for m in msgs if m["role"] == "tool"][0]
    assert "User denied" in tool_msg["content"]


def test_run_agent_dict_chunks_and_block_content(monkeypatch):
    def fake_stream(*args, **kwargs):
        yield {
            "choices": [
                {
                    "delta": {
                        "content": [{"type": "text", "text": "block reply"}],
                        "tool_calls": None,
                    },
                    "finish_reason": "stop",
                }
            ]
        }

    monkeypatch.setattr(agent, "create_completion", fake_stream)
    msgs = [{"role": "user", "content": "hi"}]
    reply = run_agent(msgs, [ReadFileTool()], config=AgentConfig(max_iterations=3))
    assert reply == "block reply"


def test_run_agent_legacy_function_call(monkeypatch):
    state = {"n": 0}

    def fake_stream(*args, **kwargs):
        if state["n"] == 0:
            state["n"] += 1
            yield {
                "choices": [
                    {
                        "delta": {
                            "function_call": {
                                "name": "read_file",
                                "arguments": '{"path": "/missing/x"}',
                            }
                        },
                        "finish_reason": "function_call",
                    }
                ]
            }
        else:
            yield {
                "choices": [{"delta": {"content": "done2"}, "finish_reason": "stop"}]
            }

    monkeypatch.setattr(agent, "create_completion", fake_stream)
    msgs = [{"role": "user", "content": "go"}]
    reply = run_agent(msgs, [ReadFileTool()], config=AgentConfig(max_iterations=3))
    assert reply == "done2"
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert tool_msgs and "File not found" in tool_msgs[0]["content"]


def test_run_agent_dict_arguments(monkeypatch):
    state = {"n": 0}

    def fake_stream(*args, **kwargs):
        if state["n"] == 0:
            state["n"] += 1
            yield {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c9",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": {"path": "/missing/y"},
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        else:
            yield {
                "choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]
            }

    monkeypatch.setattr(agent, "create_completion", fake_stream)
    msgs = [{"role": "user", "content": "go"}]
    reply = run_agent(msgs, [ReadFileTool()], config=AgentConfig(max_iterations=3))
    assert reply == "ok"
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert tool_msgs and "File not found" in tool_msgs[0]["content"]


def test_run_agent_synthesizes_missing_tool_call_id(monkeypatch):
    state = {"n": 0}

    def fake_stream(*args, **kwargs):
        if state["n"] == 0:
            state["n"] += 1
            yield {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path": "/missing/z"}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        else:
            yield {
                "choices": [{"delta": {"content": "final"}, "finish_reason": "stop"}]
            }

    monkeypatch.setattr(agent, "create_completion", fake_stream)
    msgs = [{"role": "user", "content": "go"}]
    run_agent(msgs, [ReadFileTool()], config=AgentConfig(max_iterations=3))
    asst = [m for m in msgs if m["role"] == "assistant"][0]
    assert asst["tool_calls"][0]["id"] == "call_0"