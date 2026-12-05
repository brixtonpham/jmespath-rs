use std::fmt;

#[cfg(feature = "python")]
use pyo3::prelude::*;

/// Errors raised while lexing, parsing, or evaluating a JMESPath expression.
#[derive(Debug, Clone, PartialEq)]
pub enum JmesPathError {
    EmptyExpression,
    Lexer {
        position: usize,
        value: String,
        message: String,
        expression: Option<String>,
    },
    Parse {
        position: usize,
        token_value: String,
        token_type: String,
        message: String,
        expression: Option<String>,
    },
    IncompleteExpression {
        position: usize,
        expression: String,
    },
    Arity {
        expected: usize,
        actual: usize,
        function_name: String,
    },
    VariadicArity {
        expected: usize,
        actual: usize,
        function_name: String,
    },
    TypeError {
        function_name: String,
        current_value: String,
        actual_type: String,
        expected_types: Vec<String>,
    },
    UnknownFunction {
        name: String,
    },
    InvalidValue {
        message: String,
    },
}

impl JmesPathError {
    pub fn with_expression(mut self, expr: &str) -> Self {
        match &mut self {
            JmesPathError::Lexer { expression, .. } | JmesPathError::Parse { expression, .. } => {
                *expression = Some(expr.to_string());
            }
            JmesPathError::IncompleteExpression {
                position,
                expression,
            } => {
                *expression = expr.to_string();
                *position = expr.chars().count();
            }
            _ => {}
        }
        self
    }

    #[cfg(feature = "python")]
    pub fn into_py_err(self, py: Python<'_>) -> PyErr {
        let Ok(mod_exc) = py.import("jmespath_rs.exceptions") else {
            return pyo3::exceptions::PyValueError::new_err(self.to_string());
        };
        let exc_res = match self {
            JmesPathError::EmptyExpression => mod_exc
                .getattr("EmptyExpressionError")
                .and_then(|cls| cls.call0()),
            JmesPathError::Lexer {
                position,
                value,
                message,
                expression,
            } => mod_exc
                .getattr("LexerError")
                .and_then(|cls| cls.call1((position, value, message, expression))),
            JmesPathError::Parse {
                position,
                token_value,
                token_type,
                message,
                expression,
            } => mod_exc.getattr("ParseError").and_then(|cls| {
                let exc = cls.call1((position, token_value, token_type, message))?;
                if let Some(expr) = expression {
                    exc.setattr("expression", expr)?;
                }
                Ok(exc)
            }),
            JmesPathError::IncompleteExpression {
                position,
                expression,
            } => mod_exc
                .getattr("IncompleteExpressionError")
                .and_then(|cls| {
                    let exc = cls.call1((position, "", "eof"))?;
                    exc.call_method1("set_expression", (expression,))?;
                    Ok(exc)
                }),
            JmesPathError::Arity {
                expected,
                actual,
                function_name,
            } => mod_exc
                .getattr("ArityError")
                .and_then(|cls| cls.call1((expected, actual, function_name))),
            JmesPathError::VariadicArity {
                expected,
                actual,
                function_name,
            } => mod_exc
                .getattr("VariadictArityError")
                .and_then(|cls| cls.call1((expected, actual, function_name))),
            JmesPathError::TypeError {
                function_name,
                current_value,
                actual_type,
                expected_types,
            } => mod_exc.getattr("JMESPathTypeError").and_then(|cls| {
                cls.call1((function_name, current_value, actual_type, expected_types))
            }),
            JmesPathError::UnknownFunction { name } => mod_exc
                .getattr("UnknownFunctionError")
                .and_then(|cls| cls.call1((format!("Unknown function: {name}()"),))),
            JmesPathError::InvalidValue { message } => mod_exc
                .getattr("JMESPathError")
                .and_then(|cls| cls.call1((message,))),
        };
        match exc_res {
            Ok(exc) => PyErr::from_value(exc),
            Err(err) => err,
        }
    }
}

/// Construct a `JMESPathTypeError` carrying the actual Python value object.
#[cfg(feature = "python")]
pub fn py_type_error<'py>(
    py: Python<'py>,
    function_name: &str,
    current_value: &Bound<'py, PyAny>,
    actual_type: &str,
    expected_types: &[&str],
) -> PyErr {
    let Ok(mod_exc) = py.import("jmespath_rs.exceptions") else {
        return pyo3::exceptions::PyValueError::new_err(format!(
            "In function {function_name}(), invalid type, received: \"{actual_type}\""
        ));
    };
    let expected_vec: Vec<&str> = expected_types.to_vec();
    match mod_exc
        .getattr("JMESPathTypeError")
        .and_then(|cls| cls.call1((function_name, current_value, actual_type, expected_vec)))
    {
        Ok(exc) => PyErr::from_value(exc),
        Err(err) => err,
    }
}

impl fmt::Display for JmesPathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JmesPathError::EmptyExpression => {
                write!(f, "Invalid JMESPath expression: cannot be empty.")
            }
            JmesPathError::Lexer {
                position,
                message,
                expression,
                ..
            } => {
                let expr = expression.as_deref().unwrap_or("");
                let underline = format!("{}^", " ".repeat(*position));
                write!(
                    f,
                    "Bad jmespath expression: {message}:\n{expr}\n{underline}"
                )
            }
            JmesPathError::Parse {
                position,
                token_value,
                token_type,
                message,
                expression,
            } => {
                let expr = expression.as_deref().unwrap_or("");
                let underline = format!("{}^", " ".repeat(*position + 1));
                write!(
                    f,
                    "{message}: Parse error at column {position}, token \"{token_value}\" ({}), for expression:\n\"{expr}\"\n{underline}",
                    token_type.to_uppercase()
                )
            }
            JmesPathError::IncompleteExpression {
                position,
                expression,
            } => {
                let underline = format!("{}^", " ".repeat(*position + 1));
                write!(
                    f,
                    "Invalid jmespath expression: Incomplete expression:\n\"{expression}\"\n{underline}"
                )
            }
            JmesPathError::Arity {
                expected,
                actual,
                function_name,
            } => {
                let word = if *expected == 1 {
                    "argument"
                } else {
                    "arguments"
                };
                write!(
                    f,
                    "Expected {expected} {word} for function {function_name}(), received {actual}"
                )
            }
            JmesPathError::VariadicArity {
                expected,
                actual,
                function_name,
            } => {
                let word = if *expected == 1 {
                    "argument"
                } else {
                    "arguments"
                };
                write!(
                    f,
                    "Expected at least {expected} {word} for function {function_name}(), received {actual}"
                )
            }
            JmesPathError::TypeError {
                function_name,
                current_value,
                actual_type,
                expected_types,
            } => {
                write!(
                    f,
                    "In function {function_name}(), invalid type for value: {current_value}, expected one of: {expected_types:?}, received: \"{actual_type}\""
                )
            }
            JmesPathError::UnknownFunction { name } => {
                write!(f, "Unknown function: {name}()")
            }
            JmesPathError::InvalidValue { message } => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for JmesPathError {}
