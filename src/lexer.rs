use serde_json::Value;

use crate::error::JmesPathError;

/// All JMESPath token types, matching upstream `jmespath.lexer` names exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Dot,
    Star,
    Rbracket,
    Comma,
    Colon,
    Current,
    Lparen,
    Rparen,
    Lbrace,
    Rbrace,
    UnquotedIdentifier,
    QuotedIdentifier,
    Flatten,
    Filter,
    Lbracket,
    Literal,
    Or,
    Pipe,
    And,
    Expref,
    Number,
    Lte,
    Lt,
    Gte,
    Gt,
    Ne,
    Not,
    Eq,
    Eof,
}

impl TokenKind {
    pub fn as_str(self) -> &'static str {
        match self {
            TokenKind::Dot => "dot",
            TokenKind::Star => "star",
            TokenKind::Rbracket => "rbracket",
            TokenKind::Comma => "comma",
            TokenKind::Colon => "colon",
            TokenKind::Current => "current",
            TokenKind::Lparen => "lparen",
            TokenKind::Rparen => "rparen",
            TokenKind::Lbrace => "lbrace",
            TokenKind::Rbrace => "rbrace",
            TokenKind::UnquotedIdentifier => "unquoted_identifier",
            TokenKind::QuotedIdentifier => "quoted_identifier",
            TokenKind::Flatten => "flatten",
            TokenKind::Filter => "filter",
            TokenKind::Lbracket => "lbracket",
            TokenKind::Literal => "literal",
            TokenKind::Or => "or",
            TokenKind::Pipe => "pipe",
            TokenKind::And => "and",
            TokenKind::Expref => "expref",
            TokenKind::Number => "number",
            TokenKind::Lte => "lte",
            TokenKind::Lt => "lt",
            TokenKind::Gte => "gte",
            TokenKind::Gt => "gt",
            TokenKind::Ne => "ne",
            TokenKind::Not => "not",
            TokenKind::Eq => "eq",
            TokenKind::Eof => "eof",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TokenValue {
    Str(String),
    Number(i64),
    Json(Value),
}

impl TokenValue {
    pub fn display_str(&self) -> String {
        match self {
            TokenValue::Str(s) => s.clone(),
            TokenValue::Number(n) => n.to_string(),
            TokenValue::Json(v) => match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub value: TokenValue,
    pub start: usize,
    pub end: usize,
}

/// Result of lexing an expression, including whether deprecated JEP-12 backtick syntax was used.
#[derive(Debug, Clone)]
pub struct LexResult {
    pub tokens: Vec<Token>,
    pub had_deprecated_literal: bool,
}

struct Lexer<'a> {
    expression: &'a str,
    chars: Vec<char>,
    pos: usize,
    current: Option<char>,
    had_deprecated_literal: bool,
}

impl<'a> Lexer<'a> {
    fn new(expression: &'a str) -> Result<Self, JmesPathError> {
        if expression.is_empty() {
            return Err(JmesPathError::EmptyExpression);
        }
        let chars: Vec<char> = expression.chars().collect();
        let current = Some(chars[0]);
        Ok(Self {
            expression,
            chars,
            pos: 0,
            current,
            had_deprecated_literal: false,
        })
    }

    fn next_char(&mut self) -> Option<char> {
        if self.pos == self.chars.len() - 1 {
            self.current = None;
        } else {
            self.pos += 1;
            self.current = Some(self.chars[self.pos]);
        }
        self.current
    }

    fn slice_from(&self, char_start: usize) -> String {
        self.chars[char_start..].iter().collect()
    }

    fn is_start_identifier(c: char) -> bool {
        c.is_ascii_alphabetic() || c == '_'
    }

    fn is_valid_identifier(c: char) -> bool {
        c.is_ascii_alphanumeric() || c == '_'
    }

    fn is_whitespace(c: char) -> bool {
        matches!(c, ' ' | '\t' | '\n' | '\r')
    }

    fn simple_token(c: char) -> Option<TokenKind> {
        match c {
            '.' => Some(TokenKind::Dot),
            '*' => Some(TokenKind::Star),
            ']' => Some(TokenKind::Rbracket),
            ',' => Some(TokenKind::Comma),
            ':' => Some(TokenKind::Colon),
            '@' => Some(TokenKind::Current),
            '(' => Some(TokenKind::Lparen),
            ')' => Some(TokenKind::Rparen),
            '{' => Some(TokenKind::Lbrace),
            '}' => Some(TokenKind::Rbrace),
            _ => None,
        }
    }

    fn consume_number(&mut self) -> String {
        let mut buff = String::new();
        if let Some(c) = self.current {
            buff.push(c);
        }
        while let Some(c) = self.next_char() {
            if c.is_ascii_digit() {
                buff.push(c);
            } else {
                break;
            }
        }
        buff
    }

    fn consume_until(&mut self, delimiter: char) -> Result<String, JmesPathError> {
        let start = self.pos;
        let mut buff = String::new();
        self.next_char();
        while self.current != Some(delimiter) {
            if self.current == Some('\\') {
                buff.push('\\');
                self.next_char();
            }
            match self.current {
                None => {
                    return Err(JmesPathError::Lexer {
                        position: start,
                        value: self.slice_from(start),
                        message: format!("Unclosed {delimiter} delimiter"),
                        expression: Some(self.expression.to_string()),
                    });
                }
                Some(c) => {
                    buff.push(c);
                    self.next_char();
                }
            }
        }
        // Skip the closing delimiter.
        self.next_char();
        Ok(buff)
    }

    fn consume_literal(&mut self) -> Result<Token, JmesPathError> {
        let start = self.pos;
        let raw = self.consume_until('`')?;
        let lexeme = raw.replace("\\`", "`");
        let parsed = match serde_json::from_str::<Value>(&lexeme) {
            Ok(val) => val,
            Err(_) => {
                // JEP-12 deprecated unquoted string literal fallback.
                let fallback = format!("\"{}\"", lexeme.trim_start());
                match serde_json::from_str::<Value>(&fallback) {
                    Ok(val) => {
                        self.had_deprecated_literal = true;
                        val
                    }
                    Err(_) => {
                        return Err(JmesPathError::Lexer {
                            position: start,
                            value: self.slice_from(start),
                            message: format!("Bad token {lexeme}"),
                            expression: Some(self.expression.to_string()),
                        });
                    }
                }
            }
        };
        let token_len = self.pos - start;
        Ok(Token {
            kind: TokenKind::Literal,
            value: TokenValue::Json(parsed),
            start,
            end: token_len,
        })
    }

    fn consume_quoted_identifier(&mut self) -> Result<Token, JmesPathError> {
        let start = self.pos;
        let inner = self.consume_until('"')?;
        let lexeme = format!("\"{inner}\"");
        match serde_json::from_str::<String>(&lexeme) {
            Ok(parsed) => {
                let token_len = self.pos - start;
                Ok(Token {
                    kind: TokenKind::QuotedIdentifier,
                    value: TokenValue::Str(parsed),
                    start,
                    end: token_len,
                })
            }
            Err(err) => {
                let msg = if has_invalid_unicode_escape(&inner) {
                    "Invalid \\uXXXX escape".to_string()
                } else {
                    let s = err.to_string();
                    s.split(':').next().unwrap_or(&s).to_string()
                };
                Err(JmesPathError::Lexer {
                    position: start,
                    value: lexeme,
                    message: msg,
                    expression: Some(self.expression.to_string()),
                })
            }
        }
    }

    fn consume_raw_string_literal(&mut self) -> Result<Token, JmesPathError> {
        let start = self.pos;
        let raw = self.consume_until('\'')?;
        let lexeme = raw.replace("\\'", "'");
        let token_len = self.pos - start;
        Ok(Token {
            kind: TokenKind::Literal,
            value: TokenValue::Json(Value::String(lexeme)),
            start,
            end: token_len,
        })
    }

    fn match_or_else(
        &mut self,
        expected: char,
        match_kind: TokenKind,
        else_kind: TokenKind,
    ) -> Token {
        let start = self.pos;
        let current = self.current.unwrap_or('\0');
        let next = self.next_char();
        if next == Some(expected) {
            self.next_char();
            let mut s = String::with_capacity(2);
            s.push(current);
            s.push(expected);
            Token {
                kind: match_kind,
                value: TokenValue::Str(s),
                start,
                end: start + 1,
            }
        } else {
            Token {
                kind: else_kind,
                value: TokenValue::Str(current.to_string()),
                start,
                end: start,
            }
        }
    }

    fn tokenize(mut self) -> Result<LexResult, JmesPathError> {
        let mut tokens = Vec::with_capacity(self.chars.len().min(64));
        while let Some(c) = self.current {
            if let Some(kind) = Self::simple_token(c) {
                let start = self.pos;
                tokens.push(Token {
                    kind,
                    value: TokenValue::Str(c.to_string()),
                    start,
                    end: start + 1,
                });
                self.next_char();
            } else if Self::is_start_identifier(c) {
                let start = self.pos;
                let mut buff = String::new();
                buff.push(c);
                while let Some(nc) = self.next_char() {
                    if Self::is_valid_identifier(nc) {
                        buff.push(nc);
                    } else {
                        break;
                    }
                }
                let end = start + buff.len();
                tokens.push(Token {
                    kind: TokenKind::UnquotedIdentifier,
                    value: TokenValue::Str(buff),
                    start,
                    end,
                });
            } else if Self::is_whitespace(c) {
                self.next_char();
            } else if c == '[' {
                let start = self.pos;
                match self.next_char() {
                    Some(']') => {
                        self.next_char();
                        tokens.push(Token {
                            kind: TokenKind::Flatten,
                            value: TokenValue::Str("[]".to_string()),
                            start,
                            end: start + 2,
                        });
                    }
                    Some('?') => {
                        self.next_char();
                        tokens.push(Token {
                            kind: TokenKind::Filter,
                            value: TokenValue::Str("[?".to_string()),
                            start,
                            end: start + 2,
                        });
                    }
                    _ => {
                        tokens.push(Token {
                            kind: TokenKind::Lbracket,
                            value: TokenValue::Str("[".to_string()),
                            start,
                            end: start + 1,
                        });
                    }
                }
            } else if c == '\'' {
                tokens.push(self.consume_raw_string_literal()?);
            } else if c == '|' {
                tokens.push(self.match_or_else('|', TokenKind::Or, TokenKind::Pipe));
            } else if c == '&' {
                tokens.push(self.match_or_else('&', TokenKind::And, TokenKind::Expref));
            } else if c == '`' {
                tokens.push(self.consume_literal()?);
            } else if c.is_ascii_digit() {
                let start = self.pos;
                let buff = self.consume_number();
                let len = buff.len();
                let num = buff.parse::<i64>().map_err(|_| JmesPathError::Lexer {
                    position: start,
                    value: buff.clone(),
                    message: format!("Invalid number '{buff}'"),
                    expression: Some(self.expression.to_string()),
                })?;
                tokens.push(Token {
                    kind: TokenKind::Number,
                    value: TokenValue::Number(num),
                    start,
                    end: start + len,
                });
            } else if c == '-' {
                let start = self.pos;
                let buff = self.consume_number();
                if buff.len() > 1 {
                    let len = buff.len();
                    let num = buff.parse::<i64>().map_err(|_| JmesPathError::Lexer {
                        position: start,
                        value: buff.clone(),
                        message: format!("Invalid number '{buff}'"),
                        expression: Some(self.expression.to_string()),
                    })?;
                    tokens.push(Token {
                        kind: TokenKind::Number,
                        value: TokenValue::Number(num),
                        start,
                        end: start + len,
                    });
                } else {
                    return Err(JmesPathError::Lexer {
                        position: start,
                        value: buff.clone(),
                        message: format!("Unknown token '{buff}'"),
                        expression: Some(self.expression.to_string()),
                    });
                }
            } else if c == '"' {
                tokens.push(self.consume_quoted_identifier()?);
            } else if c == '<' {
                tokens.push(self.match_or_else('=', TokenKind::Lte, TokenKind::Lt));
            } else if c == '>' {
                tokens.push(self.match_or_else('=', TokenKind::Gte, TokenKind::Gt));
            } else if c == '!' {
                tokens.push(self.match_or_else('=', TokenKind::Ne, TokenKind::Not));
            } else if c == '=' {
                if self.next_char() == Some('=') {
                    let eq_pos = self.pos;
                    tokens.push(Token {
                        kind: TokenKind::Eq,
                        value: TokenValue::Str("==".to_string()),
                        start: eq_pos - 1,
                        end: eq_pos,
                    });
                    self.next_char();
                } else {
                    let position = if self.current.is_none() {
                        self.pos
                    } else {
                        self.pos - 1
                    };
                    return Err(JmesPathError::Lexer {
                        position,
                        value: "=".to_string(),
                        message: "Unknown token '='".to_string(),
                        expression: Some(self.expression.to_string()),
                    });
                }
            } else {
                return Err(JmesPathError::Lexer {
                    position: self.pos,
                    value: c.to_string(),
                    message: format!("Unknown token {c}"),
                    expression: Some(self.expression.to_string()),
                });
            }
        }
        let len = self.chars.len();
        tokens.push(Token {
            kind: TokenKind::Eof,
            value: TokenValue::Str(String::new()),
            start: len,
            end: len,
        });
        Ok(LexResult {
            tokens,
            had_deprecated_literal: self.had_deprecated_literal,
        })
    }
}

fn has_invalid_unicode_escape(inner: &str) -> bool {
    let chars: Vec<char> = inner.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\\' {
            if i + 1 < chars.len() && chars[i + 1] == 'u' {
                if i + 5 >= chars.len()
                    || !chars[i + 2..i + 6].iter().all(|c| c.is_ascii_hexdigit())
                {
                    return true;
                }
                i += 6;
                continue;
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    false
}

/// Tokenize a JMESPath expression string.
pub fn tokenize(expression: &str) -> Result<LexResult, JmesPathError> {
    Lexer::new(expression)?.tokenize()
}
