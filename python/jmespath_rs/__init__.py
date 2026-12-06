"""Fast, safe, drop-in Rust replacement for Python's `jmespath`."""

from __future__ import annotations

import threading
from typing import Any

from jmespath_rs import _core, ast, exceptions, functions, lexer, parser, visitor
from jmespath_rs.parser import ParsedResult
from jmespath_rs.visitor import Options

__version__ = "0.1.1"

_PATCH_LOCK = threading.Lock()
_PATCH_ORIGINALS: dict[str, Any] | None = None


def compile(expression: str) -> ParsedResult:
    """Compile a JMESPath expression into a reusable `ParsedResult`."""
    return _core.compile(expression)


def search(expression: str, data: Any, options: Options | None = None) -> Any:
    """Evaluate a JMESPath expression directly against Python data structures."""
    return _core.search(expression, data, options)


def search_json(
    expression: str,
    data: bytes | str,
    options: Options | None = None,
) -> Any:
    """Parse raw UTF-8 JSON bytes or str and evaluate a JMESPath query in Rust with GIL released."""
    return _core.search_json(expression, data, options)


def patch() -> bool:
    """Monkey-patch upstream `jmespath` to route `search()` and `compile()` through `jmespath_rs`.

    Returns `True` if patching was applied, or `False` if already patched.
    """
    global _PATCH_ORIGINALS
    with _PATCH_LOCK:
        if _PATCH_ORIGINALS is not None:
            return False
        import jmespath  # type: ignore[import-untyped]
        import jmespath.parser as _jp_parser  # type: ignore[import-untyped]

        _PATCH_ORIGINALS = {
            "module": jmespath,
            "parser_module": _jp_parser,
            "search": jmespath.search,
            "compile": jmespath.compile,
            "parser_parse": _jp_parser.Parser.parse,
            "parser_purge": _jp_parser.Parser.purge,
        }

        def _patched_parse(self: Any, expression: str) -> ParsedResult:
            return _core.compile(expression)

        @classmethod  # type: ignore[misc]
        def _patched_purge(cls: Any) -> None:
            _core.purge_cache()

        jmespath.search = search
        jmespath.compile = compile
        _jp_parser.Parser.parse = _patched_parse
        _jp_parser.Parser.purge = _patched_purge
        return True


def unpatch() -> bool:
    """Restore upstream `jmespath` after `patch()`.

    Returns `True` if original functions were restored, or `False` if not patched.
    """
    global _PATCH_ORIGINALS
    with _PATCH_LOCK:
        if _PATCH_ORIGINALS is None:
            return False
        orig = _PATCH_ORIGINALS
        orig["module"].search = orig["search"]
        orig["module"].compile = orig["compile"]
        orig["parser_module"].Parser.parse = orig["parser_parse"]
        orig["parser_module"].Parser.purge = orig["parser_purge"]
        _PATCH_ORIGINALS = None
        return True


__all__ = [
    "Options",
    "ParsedResult",
    "__version__",
    "ast",
    "compile",
    "exceptions",
    "functions",
    "lexer",
    "parser",
    "patch",
    "search",
    "search_json",
    "unpatch",
    "visitor",
]
