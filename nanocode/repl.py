"""A tiny persistent Python REPL namespace.

Stores large values under generated variable names and lets ``run_code``
execute snippets against them with a restricted builtins dict so this
cannot be used as an unsandboxed shell (no ``open``, ``os``,
``subprocess``, ``__import__``).
"""

from __future__ import annotations

import ast
import builtins
import io
from contextlib import redirect_stdout
from typing import Final

_namespace: Final[dict[str, object]] = {}
_next_index: int = 1

# Restricted builtins for run_code: nothing that reaches the filesystem,
# the process, or the import system.
_ALLOWED_BUILTINS: Final[dict[str, object]] = {
    name: getattr(builtins, name, None)
    for name in (
        "abs",
        "all",
        "any",
        "bin",
        "bool",
        "bytearray",
        "bytes",
        "callable",
        "chr",
        "complex",
        "dict",
        "divmod",
        "enumerate",
        "filter",
        "float",
        "format",
        "frozenset",
        "hash",
        "hex",
        "int",
        "isinstance",
        "issubclass",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "oct",
        "ord",
        "pow",
        "print",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    )
}


def store(value: str) -> str:
    """Store a value in the namespace, returning its generated variable name."""
    global _next_index
    name = f"_var_{_next_index}"
    _next_index += 1
    _namespace[name] = value
    return name


def get(name: str) -> str | None:
    """Retrieve a stored value, or None if the name does not exist."""
    value = _namespace.get(name)
    return value if isinstance(value, str) else None


# Names that are rejected anywhere in a snippet (imports, calls, or plain
# references). Cheap guard against the obvious escapes a model might emit.
_FORBIDDEN_NAMES: Final[frozenset[str]] = frozenset(
    {
        "__import__",
        "__builtins__",
        "open",
        "exec",
        "eval",
        "compile",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
    }
)


def _validate_code(code: str) -> None:
    """Reject obviously unsafe constructs before exec/eval.

    Blocks imports, calls to ``__import__``/``open``/``exec``/``eval``,
    references to ``__builtins__`` and friends, and any dunder attribute
    access (``().__class__``, ``__bases__``, etc.). Not bulletproof, but
    catches the footguns a model is likely to generate accidentally.
    """
    tree = ast.parse(code)  # lets SyntaxError propagate like compile would

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Rejected: import statements are not allowed in python_repl.")
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr.endswith("__"):
                raise ValueError(
                    f"Rejected: dunder attribute access {attr!r} is not allowed "
                    "in python_repl."
                )
        if isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES:
                raise ValueError(
                    f"Rejected: reference to {node.id!r} is not allowed in python_repl."
                )


def run_code(code: str) -> str:
    """Execute Python code against the namespace, returning what was printed.

    If nothing is printed, returns the repr of the last expression's value.
    Raises ``ValueError`` for obviously unsafe constructs.
    """
    _validate_code(code)

    namespace: dict[str, object] = {"__builtins__": _ALLOWED_BUILTINS}
    namespace.update(_namespace)

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        try:
            compiled = compile(code, "<repl>", "exec")
            exec(compiled, namespace)
        except SystemExit:
            pass

    # Persist any bindings created or reassigned by the snippet.
    for key, value in namespace.items():
        if key != "__builtins__":
            _namespace[key] = value

    printed = buffer.getvalue()
    if printed:
        return printed

    # No output; try to evaluate the code as a single expression.
    try:
        value = eval(code, namespace)
    except (SyntaxError, TypeError):
        return ""
    return repr(value)


def clear() -> None:
    """Clear the namespace (mainly useful for tests)."""
    global _next_index
    _namespace.clear()
    _next_index = 1
