"""Tests for the provider-agnostic compatibility layer."""

from nanocode import provider


class Obj:
    """Tiny attribute bag to simulate SDK objects."""

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def test_get_works_on_objects_and_dicts():
    assert provider.get({"a": 1}, "a") == 1
    assert provider.get({"a": 1}, "b", "dflt") == "dflt"
    assert provider.get(Obj(a=1), "a") == 1
    assert provider.get(Obj(a=1), "b", "dflt") == "dflt"


def test_extract_content_string():
    assert provider.extract_content(Obj(content="hello")) == "hello"
    assert provider.extract_content({"content": "hello"}) == "hello"
    assert provider.extract_content(Obj(content=None)) == ""


def test_extract_content_block_list():
    delta = Obj(content=[{"type": "text", "text": "one"}, {"type": "text", "text": "two"}])
    assert provider.extract_content(delta) == "onetwo"
    delta = Obj(content=[Obj(text="a"), Obj(text="b")])
    assert provider.extract_content(delta) == "ab"


def test_extract_reasoning_known_fields():
    assert provider.extract_reasoning(Obj(reasoning_content="deep think")) == "deep think"
    assert provider.extract_reasoning({"reasoning": "chain"}) == "chain"
    assert provider.extract_reasoning(Obj(reasoning_details="details")) == "details"


def test_extract_reasoning_list_of_dicts_and_objects():
    d1 = Obj(reasoning=[{"text": "a"}, {"text": "b"}])
    assert provider.extract_reasoning(d1) == "ab"
    d2 = Obj(reasoning=[Obj(text="x"), Obj(text="y")])
    assert provider.extract_reasoning(d2) == "xy"


def test_normalize_arguments_string_and_dict():
    assert provider.normalize_arguments('{"a": 1}') == '{"a": 1}'
    assert provider.normalize_arguments({"a": 1}) == '{"a": 1}'
    assert provider.normalize_arguments(None) == ""
    assert provider.normalize_arguments(123) == "123"


def test_iter_tool_calls_object_shape():
    delta = Obj(
        tool_calls=[
            Obj(index=0, id="t1", function=Obj(name="read_file", arguments='{"p": "x"}'))
        ]
    )
    calls = list(provider.iter_tool_calls(delta))
    assert calls == [{"index": 0, "id": "t1", "name": "read_file", "arguments": '{"p": "x"}'}]


def test_iter_tool_calls_dict_shape_and_parsed_args():
    delta = {
        "tool_calls": [
            {
                "index": 0,
                "id": "t2",
                "function": {"name": "bash", "arguments": {"command": "ls"}},
            }
        ]
    }
    calls = list(provider.iter_tool_calls(delta))
    assert calls[0]["name"] == "bash"
    assert calls[0]["arguments"] == '{"command": "ls"}'


def test_iter_tool_calls_legacy_function_call():
    delta = Obj(function_call=Obj(name="todo_write", arguments='{"items": []}'))
    calls = list(provider.iter_tool_calls(delta))
    assert len(calls) == 1
    assert calls[0]["name"] == "todo_write"
    assert calls[0]["index"] == 0


def test_iter_tool_calls_prefers_tool_calls_over_legacy():
    delta = Obj(
        tool_calls=[Obj(index=0, id="t", function=Obj(name="read_file", arguments="{}"))],
        function_call=Obj(name="todo_write", arguments="{}"),
    )
    calls = list(provider.iter_tool_calls(delta))
    assert len(calls) == 1
    assert calls[0]["name"] == "read_file"


def test_ensure_call_id():
    assert provider.ensure_call_id("real_id", 3) == "real_id"
    assert provider.ensure_call_id("", 3) == "call_3"
    assert provider.ensure_call_id("  ", 3) == "call_3"


def test_completion_to_chunks_plain_reply():
    completion = Obj(
        choices=[Obj(message=Obj(content="hi", tool_calls=None), finish_reason="stop")]
    )
    chunks = list(provider.completion_to_chunks(completion))
    assert len(chunks) == 1
    reply, calls, finish = None, None, None
    # re-parse through the same accessor used by the agent
    delta = provider.get(chunks[0].choices[0], "delta", {})
    assert provider.extract_content(delta) == "hi"
    assert provider.get(chunks[0].choices[0], "finish_reason", None) == "stop"


def test_completion_to_chunks_with_tool_calls():
    completion = Obj(
        choices=[
            Obj(
                message=Obj(
                    content="",
                    tool_calls=[
                        Obj(
                            id="c0",
                            function=Obj(name="bash", arguments='{"command": "pwd"}'),
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ]
    )
    chunks = list(provider.completion_to_chunks(completion))
    delta = provider.get(chunks[0].choices[0], "delta", {})
    calls = list(provider.iter_tool_calls(delta))
    assert calls[0]["name"] == "bash"
    assert calls[0]["arguments"] == '{"command": "pwd"}'