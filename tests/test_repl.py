"""Tests for the persistent REPL namespace."""

import pytest

from nanocode.repl import clear, get, run_code, store


@pytest.fixture(autouse=True)
def _clear_repl():
    clear()
    yield
    clear()


def test_store_returns_incrementing_names():
    a = store("first")
    b = store("second")
    assert a == "_var_1"
    assert b == "_var_2"


def test_get_retrieves_stored_value():
    name = store("hello")
    assert get(name) == "hello"


def test_get_unknown_name_returns_none():
    assert get("_var_999") is None


def test_get_non_string_returns_none():
    name = store("data")
    from nanocode import repl

    repl._namespace[name] = 123  # type: ignore[assignment]
    assert get(name) is None


def test_clear_resets_namespace_and_counter():
    store("a")
    clear()
    assert get("_var_1") is None
    assert store("b") == "_var_1"


def test_run_code_expression_returns_repr():
    assert run_code("1 + 1") == "2"
    assert run_code("[1, 2, 3][-1]") == "3"


def test_run_code_captures_stdout():
    assert run_code('print("hi")') == "hi\n"


def test_run_code_uses_stored_variables_as_locals():
    name = store("abc")
    assert run_code(f"{name}.upper()") == "'ABC'"
    assert run_code(f"{name} + 'x'") == "'abcx'"


def test_run_code_stores_new_variables():
    run_code("_computed = 40 + 2")
    assert run_code("_computed") == "42"


def test_open_blocked():
    with pytest.raises(ValueError):
        run_code('open("/etc/hostname")')


def test_import_blocked():
    with pytest.raises(ValueError):
        run_code('__import__("os")')


def test_os_not_available():
    with pytest.raises(NameError):
        run_code("os.getcwd()")


def test_subprocess_not_available():
    with pytest.raises(NameError):
        run_code("subprocess.run(['ls'])")
def test_run_code_empty_output_returns_empty():
    assert run_code("x = 5") == ""


def test_run_code_exception_propagates():
    with pytest.raises(ZeroDivisionError):
        run_code("1 / 0")


def test_import_statement_blocked():
    with pytest.raises(ValueError):
        run_code("import os")
    with pytest.raises(ValueError):
        run_code("from os import system")


def test_call_and_ref_escapes_blocked():
    for code in (
        '__import__("os")',
        'open("/etc/passwd")',
        'exec("1")',
        'eval("1")',
        'compile("1", "<s>", "exec")',
        'globals()',
        'getattr(x, "__class__")',
    ):
        with pytest.raises(ValueError):
            run_code(code)


def test_dunder_attribute_access_blocked():
    for code in ("().__class__", "().__class__.__bases__", 'x = "s".__len__()'):
        with pytest.raises(ValueError):
            run_code(code)


def test_validate_still_allows_normal_code():
    assert run_code("sum(i for i in range(5))") == "10"
    assert run_code('sorted([3, 1, 2])') == "[1, 2, 3]"
