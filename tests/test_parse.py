"""Tests for the streaming parser."""

from nanocode.agent import parse_tool_calls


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


class ToolCallDelta:
    def __init__(self, index, id=None, name=None, arguments=None):
        self.index = index
        self.id = id
        self.function = type("F", (), {"name": name, "arguments": arguments})()


def tc(index, id=None, name=None, arguments=None):
    """Build a single tool-call delta as one stream chunk."""
    delta = Delta(tool_calls=[ToolCallDelta(index, id=id, name=name, arguments=arguments)])
    return Chunk([Choice(delta)])


def test_empty_choices_are_skipped():
    reply, calls, finish = parse_tool_calls([Chunk([])])
    assert reply == "" and calls == [] and finish is None


def test_content_streaming():
    stream = [
        Chunk([Choice(Delta(content="hel"))]),
        Chunk([Choice(Delta(content="lo"))]),
        Chunk([Choice(Delta(content=""), finish="stop")]),
    ]
    reply, calls, finish = parse_tool_calls(stream)
    assert reply == "hello"
    assert calls == []
    assert finish == "stop"


def test_reasoning_as_list_and_content():
    class Part:
        def __init__(self, t):
            self.text = t

    stream = [
        Chunk([Choice(Delta(reasoning=[Part("think "), Part("hard")]))]),
        Chunk([Choice(Delta(content="answer"))]),
        Chunk([Choice(Delta(content=""), finish="stop")]),
    ]
    reply, calls, finish = parse_tool_calls(stream)
    assert reply == "answer"
    assert calls == []
    assert finish == "stop"


def test_tool_call_accumulation_across_chunks():
    stream = [
        tc(0, id="call_1", name="read_file"),
        tc(0, arguments='{"pat'),
        tc(0, arguments='h": "x"}'),
        Chunk([Choice(Delta(content=""), finish="tool_calls")]),
    ]
    reply, calls, finish = parse_tool_calls(stream)
    assert finish == "tool_calls"
    assert len(calls) == 1
    assert calls[0].id == "call_1"
    assert calls[0].name == "read_file"
    assert calls[0].arguments == '{"path": "x"}'


def test_tool_call_id_not_duplicated_when_repeated():
    # Some providers repeat the full id on every delta chunk.
    stream = [
        tc(0, id="call_9", name="read_file"),
        tc(0, id="call_9", arguments='{"path": "x"}'),
        Chunk([Choice(Delta(content=""), finish="tool_calls")]),
    ]
    reply, calls, finish = parse_tool_calls(stream)
    assert calls[0].id == "call_9"