from jmespath_rs import _core

ParsedResult = _core.CompiledExpression


class Parser:
    """JMESPath parser backed by the Rust Pratt parser and thread-safe LRU cache."""

    _MAX_SIZE = _core.CACHE_MAX_SIZE

    def __init__(self, lookahead=2):
        self._buffer_size = lookahead

    def parse(self, expression):
        return _core.compile(expression)

    @classmethod
    def purge(cls):
        """Clear the compiled expression cache."""
        _core.purge_cache()
