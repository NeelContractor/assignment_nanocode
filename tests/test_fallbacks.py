"""Tests for create_completion's model fallbacks (no-tools, non-streaming)."""

import pytest
from openai import BadRequestError

from nanocode import agent, provider


class FakeResponse:
    status_code = 400
    headers = {}
    request = None


class Obj:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _err(msg):
    return BadRequestError(msg, response=FakeResponse(), body=None)


def test_tools_unsupported_falls_back_to_tool_less(monkeypatch):
    class FakeCompletions:
        def __init__(self):
            self.tool_attempts = 0

        def create(self, **kw):
            if "tools" in kw:
                self.tool_attempts += 1
                raise _err("tools are not supported by this model")
            chunk = provider._Chunk(
                [provider._Choice(provider._Delta(content="no tools reply"), "stop")]
            )
            return iter([chunk])

    class FakeChat:
        def __init__(self):
            self.completions = FakeCompletions()

    class FakeClient:
        def __init__(self):
            self.chat = FakeChat()

    fake = FakeClient()
    monkeypatch.setattr(agent, "client", fake)
    monkeypatch.setattr(agent, "_tools_unsupported", False)

    schemas = [{"type": "function", "function": {"name": "x", "parameters": {}}}]
    stream = agent.create_completion([{"role": "user", "content": "hi"}], schemas)
    chunks = list(stream)

    assert fake.chat.completions.tool_attempts == 1
    assert agent._tools_unsupported is True
    delta = provider.get(chunks[0].choices[0], "delta", {})
    assert provider.extract_content(delta) == "no tools reply"


def test_streaming_unsupported_falls_back_to_non_stream(monkeypatch):
    class FakeCompletions:
        def __init__(self):
            self.calls = []

        def create(self, **kw):
            self.calls.append(kw.get("stream"))
            if kw.get("stream"):
                raise _err("streaming option is not supported")
            return Obj(
                choices=[
                    Obj(
                        message=Obj(content="hello nonstream", tool_calls=None),
                        finish_reason="stop",
                    )
                ]
            )

    class FakeChat:
        def __init__(self):
            self.completions = FakeCompletions()

    class FakeClient:
        def __init__(self):
            self.chat = FakeChat()

    fake = FakeClient()
    monkeypatch.setattr(agent, "client", fake)
    monkeypatch.setattr(agent, "_tools_unsupported", False)

    stream = agent.create_completion([{"role": "user", "content": "hi"}], [])
    chunks = list(stream)

    assert fake.chat.completions.calls == [True, False]
    delta = provider.get(chunks[0].choices[0], "delta", {})
    assert provider.extract_content(delta) == "hello nonstream"


def test_client_error_is_not_retried(monkeypatch):
    class FakeCompletions:
        def create(self, **kw):
            raise _err("bad request that mentions neither tools nor stream")

    class FakeChat:
        def __init__(self):
            self.completions = FakeCompletions()

    class FakeClient:
        def __init__(self):
            self.chat = FakeChat()

    monkeypatch.setattr(agent, "client", FakeClient())

    with pytest.raises(BadRequestError):
        agent.create_completion([{"role": "user", "content": "hi"}], [])