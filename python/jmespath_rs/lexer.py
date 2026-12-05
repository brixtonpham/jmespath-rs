from jmespath_rs import _core


class Lexer:
    """JMESPath lexer backed by the Rust tokenizer."""

    def tokenize(self, expression):
        yield from _core.tokenize(expression)
