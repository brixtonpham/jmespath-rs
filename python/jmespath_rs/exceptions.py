from jmespath_rs.compat import with_str_method

try:
    import jmespath.exceptions as _upstream_exceptions  # type: ignore[import-untyped]
except ImportError:
    _upstream_exceptions = None

if getattr(_upstream_exceptions, "__name__", None) == __name__:
    _upstream_exceptions = None


def _bases(primary: type, upstream_name: str) -> tuple[type, ...]:
    if _upstream_exceptions is not None:
        upstream_cls = getattr(_upstream_exceptions, upstream_name, None)
        if isinstance(upstream_cls, type) and issubclass(upstream_cls, BaseException):
            return (primary, upstream_cls)
    return (primary,)


_JMESPATH_ERROR_BASE: type = (
    _upstream_exceptions.JMESPathError
    if _upstream_exceptions is not None and hasattr(_upstream_exceptions, "JMESPathError")
    else ValueError
)


class JMESPathError(_JMESPATH_ERROR_BASE):
    pass


@with_str_method
class ParseError(*_bases(JMESPathError, "ParseError")):
    _ERROR_MESSAGE = "Invalid jmespath expression"

    def __init__(self, lex_position, token_value, token_type, msg=_ERROR_MESSAGE):
        ValueError.__init__(self, lex_position, token_value, token_type)
        self.lex_position = lex_position
        self.token_value = token_value
        self.token_type = token_type.upper()
        self.msg = msg
        self.expression = None

    def __str__(self):
        underline = " " * (self.lex_position + 1) + "^"
        return (
            f'{self.msg}: Parse error at column {self.lex_position}, '
            f'token "{self.token_value}" ({self.token_type}), for expression:\n'
            f'"{self.expression}"\n{underline}'
        )


@with_str_method
class IncompleteExpressionError(*_bases(ParseError, "IncompleteExpressionError")):
    def set_expression(self, expression):
        self.expression = expression
        self.lex_position = len(expression)
        self.token_type = None
        self.token_value = None

    def __str__(self):
        underline = " " * (self.lex_position + 1) + "^"
        return (
            "Invalid jmespath expression: Incomplete expression:\n"
            f'"{self.expression}"\n{underline}'
        )


@with_str_method
class LexerError(*_bases(ParseError, "LexerError")):
    def __init__(self, lexer_position, lexer_value, message, expression=None):
        self.lexer_position = lexer_position
        self.lexer_value = lexer_value
        self.message = message
        ParseError.__init__(self, lexer_position, lexer_value, message)
        self.expression = expression

    def __str__(self):
        underline = " " * self.lexer_position + "^"
        return f"Bad jmespath expression: {self.message}:\n{self.expression}\n{underline}"


@with_str_method
class ArityError(*_bases(ParseError, "ArityError")):
    def __init__(self, expected, actual, name):
        self.expected_arity = expected
        self.actual_arity = actual
        self.function_name = name
        self.expression = None

    def __str__(self):
        plural = self._pluralize("argument", self.expected_arity)
        return (
            f"Expected {self.expected_arity} {plural} for function "
            f"{self.function_name}(), received {self.actual_arity}"
        )

    def _pluralize(self, word, count):
        if count == 1:
            return word
        return word + "s"


@with_str_method
class VariadictArityError(*_bases(ArityError, "VariadictArityError")):
    def __str__(self):
        plural = self._pluralize("argument", self.expected_arity)
        return (
            f"Expected at least {self.expected_arity} {plural} for function "
            f"{self.function_name}(), received {self.actual_arity}"
        )


# Clean alias alongside the upstream spelling (`VariadictArityError`).
VariadicArityError = VariadictArityError


@with_str_method
class JMESPathTypeError(*_bases(JMESPathError, "JMESPathTypeError")):
    def __init__(self, function_name, current_value, actual_type, expected_types):
        self.function_name = function_name
        self.current_value = current_value
        self.actual_type = actual_type
        self.expected_types = expected_types

    def __str__(self):
        return (
            f"In function {self.function_name}(), invalid type for value: "
            f"{self.current_value}, expected one of: {self.expected_types}, "
            f'received: "{self.actual_type}"'
        )


class EmptyExpressionError(*_bases(JMESPathError, "EmptyExpressionError")):
    def __init__(self):
        ValueError.__init__(self, "Invalid JMESPath expression: cannot be empty.")


class UnknownFunctionError(*_bases(JMESPathError, "UnknownFunctionError")):
    pass
