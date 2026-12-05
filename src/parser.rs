use crate::ast::{Ast, Comparator};
use crate::error::JmesPathError;
use crate::lexer::{tokenize, Token, TokenKind, TokenValue};

const PROJECTION_STOP: u8 = 10;

fn binding_power(kind: TokenKind) -> u8 {
    match kind {
        TokenKind::Eof
        | TokenKind::UnquotedIdentifier
        | TokenKind::QuotedIdentifier
        | TokenKind::Literal
        | TokenKind::Rbracket
        | TokenKind::Rparen
        | TokenKind::Comma
        | TokenKind::Rbrace
        | TokenKind::Number
        | TokenKind::Current
        | TokenKind::Expref
        | TokenKind::Colon => 0,
        TokenKind::Pipe => 1,
        TokenKind::Or => 2,
        TokenKind::And => 3,
        TokenKind::Eq
        | TokenKind::Gt
        | TokenKind::Lt
        | TokenKind::Gte
        | TokenKind::Lte
        | TokenKind::Ne => 5,
        TokenKind::Flatten => 9,
        TokenKind::Star => 20,
        TokenKind::Filter => 21,
        TokenKind::Dot => 40,
        TokenKind::Not => 45,
        TokenKind::Lbrace => 50,
        TokenKind::Lbracket => 55,
        TokenKind::Lparen => 60,
    }
}

/// Result of parsing a JMESPath expression.
#[derive(Debug, Clone)]
pub struct ParseOutput {
    pub ast: Ast,
    pub had_deprecated_literal: bool,
}

struct Parser<'a> {
    expression: &'a str,
    tokens: Vec<Token>,
    index: usize,
}

impl<'a> Parser<'a> {
    fn new(expression: &'a str, tokens: Vec<Token>) -> Self {
        Self {
            expression,
            tokens,
            index: 0,
        }
    }

    fn current_kind(&self) -> TokenKind {
        self.tokens[self.index].kind
    }

    fn lookahead_kind(&self, offset: usize) -> TokenKind {
        self.tokens
            .get(self.index + offset)
            .map(|t| t.kind)
            .unwrap_or(TokenKind::Eof)
    }

    fn lookahead_token(&self, offset: isize) -> &Token {
        let idx =
            (self.index as isize + offset).clamp(0, (self.tokens.len() - 1) as isize) as usize;
        &self.tokens[idx]
    }

    fn advance(&mut self) {
        if self.index + 1 < self.tokens.len() {
            self.index += 1;
        }
    }

    fn parse_root(&mut self) -> Result<Ast, JmesPathError> {
        let parsed = self.expression(0)?;
        if self.current_kind() != TokenKind::Eof {
            let t = self.lookahead_token(0);
            return Err(JmesPathError::Parse {
                position: t.start,
                token_value: t.value.display_str(),
                token_type: t.kind.as_str().to_string(),
                message: format!("Unexpected token: {}", t.value.display_str()),
                expression: Some(self.expression.to_string()),
            });
        }
        Ok(parsed)
    }

    fn expression(&mut self, rbp: u8) -> Result<Ast, JmesPathError> {
        let left_token = self.tokens[self.index].clone();
        self.advance();
        let mut left = self.nud(left_token)?;
        let mut current = self.current_kind();
        while rbp < binding_power(current) {
            if !Self::has_led(current) {
                let err_tok = self.tokens[self.index].clone();
                return Err(self.parse_error_for_token(&err_tok, "invalid token"));
            }
            self.advance();
            left = self.led(current, left)?;
            current = self.current_kind();
        }
        Ok(left)
    }

    fn has_led(kind: TokenKind) -> bool {
        matches!(
            kind,
            TokenKind::Dot
                | TokenKind::Pipe
                | TokenKind::Or
                | TokenKind::And
                | TokenKind::Lparen
                | TokenKind::Filter
                | TokenKind::Eq
                | TokenKind::Ne
                | TokenKind::Gt
                | TokenKind::Gte
                | TokenKind::Lt
                | TokenKind::Lte
                | TokenKind::Flatten
                | TokenKind::Lbracket
        )
    }

    fn nud(&mut self, token: Token) -> Result<Ast, JmesPathError> {
        match token.kind {
            TokenKind::Literal => match token.value {
                TokenValue::Json(val) => Ok(Ast::Literal(val)),
                _ => unreachable!("literal token always holds Json value"),
            },
            TokenKind::UnquotedIdentifier => match token.value {
                TokenValue::Str(s) => Ok(Ast::Field(s)),
                _ => unreachable!("identifier token always holds Str value"),
            },
            TokenKind::QuotedIdentifier => {
                let name = match token.value {
                    TokenValue::Str(s) => s,
                    _ => unreachable!("quoted identifier always holds Str value"),
                };
                if self.current_kind() == TokenKind::Lparen {
                    let t = self.lookahead_token(0);
                    return Err(JmesPathError::Parse {
                        position: 0,
                        token_value: t.value.display_str(),
                        token_type: t.kind.as_str().to_string(),
                        message: "Quoted identifier not allowed for function names.".to_string(),
                        expression: Some(self.expression.to_string()),
                    });
                }
                Ok(Ast::Field(name))
            }
            TokenKind::Star => {
                let left = Ast::Identity;
                let right = if self.current_kind() == TokenKind::Rbracket {
                    Ast::Identity
                } else {
                    self.parse_projection_rhs(binding_power(TokenKind::Star))?
                };
                Ok(Ast::ValueProjection {
                    left: Box::new(left),
                    right: Box::new(right),
                })
            }
            TokenKind::Filter => self.led_filter(Ast::Identity),
            TokenKind::Lbrace => self.parse_multi_select_hash(),
            TokenKind::Lparen => {
                let expr = self.expression(0)?;
                self.match_token(TokenKind::Rparen)?;
                Ok(expr)
            }
            TokenKind::Flatten => {
                let left = Ast::Flatten(Box::new(Ast::Identity));
                let right = self.parse_projection_rhs(binding_power(TokenKind::Flatten))?;
                Ok(Ast::Projection {
                    left: Box::new(left),
                    right: Box::new(right),
                })
            }
            TokenKind::Not => {
                let expr = self.expression(binding_power(TokenKind::Not))?;
                Ok(Ast::Not(Box::new(expr)))
            }
            TokenKind::Lbracket => {
                if matches!(self.current_kind(), TokenKind::Number | TokenKind::Colon) {
                    let right = self.parse_index_expression()?;
                    self.project_if_slice(Ast::Identity, right)
                } else if self.current_kind() == TokenKind::Star
                    && self.lookahead_kind(1) == TokenKind::Rbracket
                {
                    self.advance();
                    self.advance();
                    let right = self.parse_projection_rhs(binding_power(TokenKind::Star))?;
                    Ok(Ast::Projection {
                        left: Box::new(Ast::Identity),
                        right: Box::new(right),
                    })
                } else {
                    self.parse_multi_select_list()
                }
            }
            TokenKind::Current => Ok(Ast::Current),
            TokenKind::Expref => {
                let expr = self.expression(binding_power(TokenKind::Expref))?;
                Ok(Ast::Expref(Box::new(expr)))
            }
            TokenKind::Eof => Err(JmesPathError::IncompleteExpression {
                position: self.expression.chars().count(),
                expression: self.expression.to_string(),
            }),
            _ => Err(self.parse_error_for_token(&token, "invalid token")),
        }
    }

    fn led(&mut self, kind: TokenKind, left: Ast) -> Result<Ast, JmesPathError> {
        match kind {
            TokenKind::Dot => {
                if self.current_kind() != TokenKind::Star {
                    let right = self.parse_dot_rhs(binding_power(TokenKind::Dot))?;
                    match left {
                        Ast::Subexpression(mut children) => {
                            children.push(right);
                            Ok(Ast::Subexpression(children))
                        }
                        other => Ok(Ast::Subexpression(vec![other, right])),
                    }
                } else {
                    self.advance();
                    let right = self.parse_projection_rhs(binding_power(TokenKind::Dot))?;
                    Ok(Ast::ValueProjection {
                        left: Box::new(left),
                        right: Box::new(right),
                    })
                }
            }
            TokenKind::Pipe => {
                let right = self.expression(binding_power(TokenKind::Pipe))?;
                Ok(Ast::Pipe {
                    left: Box::new(left),
                    right: Box::new(right),
                })
            }
            TokenKind::Or => {
                let right = self.expression(binding_power(TokenKind::Or))?;
                Ok(Ast::Or {
                    left: Box::new(left),
                    right: Box::new(right),
                })
            }
            TokenKind::And => {
                let right = self.expression(binding_power(TokenKind::And))?;
                Ok(Ast::And {
                    left: Box::new(left),
                    right: Box::new(right),
                })
            }
            TokenKind::Lparen => self.led_lparen(left),
            TokenKind::Filter => self.led_filter(left),
            TokenKind::Eq => self.parse_comparator(left, Comparator::Eq, TokenKind::Eq),
            TokenKind::Ne => self.parse_comparator(left, Comparator::Ne, TokenKind::Ne),
            TokenKind::Gt => self.parse_comparator(left, Comparator::Gt, TokenKind::Gt),
            TokenKind::Gte => self.parse_comparator(left, Comparator::Gte, TokenKind::Gte),
            TokenKind::Lt => self.parse_comparator(left, Comparator::Lt, TokenKind::Lt),
            TokenKind::Lte => self.parse_comparator(left, Comparator::Lte, TokenKind::Lte),
            TokenKind::Flatten => {
                let flat = Ast::Flatten(Box::new(left));
                let right = self.parse_projection_rhs(binding_power(TokenKind::Flatten))?;
                Ok(Ast::Projection {
                    left: Box::new(flat),
                    right: Box::new(right),
                })
            }
            TokenKind::Lbracket => {
                let cur = self.current_kind();
                if matches!(cur, TokenKind::Number | TokenKind::Colon) {
                    let right = self.parse_index_expression()?;
                    match left {
                        Ast::IndexExpression(mut children) => {
                            children.push(right);
                            Ok(Ast::IndexExpression(children))
                        }
                        other => self.project_if_slice(other, right),
                    }
                } else {
                    self.match_token(TokenKind::Star)?;
                    self.match_token(TokenKind::Rbracket)?;
                    let right = self.parse_projection_rhs(binding_power(TokenKind::Star))?;
                    Ok(Ast::Projection {
                        left: Box::new(left),
                        right: Box::new(right),
                    })
                }
            }
            _ => unreachable!("checked by has_led"),
        }
    }

    fn led_lparen(&mut self, left: Ast) -> Result<Ast, JmesPathError> {
        let name = match left {
            Ast::Field(name) => name,
            _ => {
                let prev_t = self.lookahead_token(-2);
                return Err(JmesPathError::Parse {
                    position: prev_t.start,
                    token_value: prev_t.value.display_str(),
                    token_type: prev_t.kind.as_str().to_string(),
                    message: format!("Invalid function name '{}'", prev_t.value.display_str()),
                    expression: Some(self.expression.to_string()),
                });
            }
        };
        let mut args = Vec::new();
        while self.current_kind() != TokenKind::Rparen {
            let expr = self.expression(0)?;
            if self.current_kind() == TokenKind::Comma {
                self.match_token(TokenKind::Comma)?;
                if self.current_kind() == TokenKind::Rparen {
                    let t = self.lookahead_token(0);
                    return Err(self.parse_error_for_token(t, "invalid token"));
                }
            } else if self.current_kind() != TokenKind::Rparen {
                self.match_token(TokenKind::Rparen)?;
            }
            args.push(expr);
        }
        self.match_token(TokenKind::Rparen)?;
        Ok(Ast::Function { name, args })
    }

    fn led_filter(&mut self, left: Ast) -> Result<Ast, JmesPathError> {
        let condition = self.expression(0)?;
        self.match_token(TokenKind::Rbracket)?;
        let right = if self.current_kind() == TokenKind::Flatten {
            Ast::Identity
        } else {
            self.parse_projection_rhs(binding_power(TokenKind::Filter))?
        };
        Ok(Ast::FilterProjection {
            left: Box::new(left),
            right: Box::new(right),
            condition: Box::new(condition),
        })
    }

    fn parse_index_expression(&mut self) -> Result<Ast, JmesPathError> {
        if self.lookahead_kind(0) == TokenKind::Colon || self.lookahead_kind(1) == TokenKind::Colon
        {
            self.parse_slice_expression()
        } else {
            let num = match self.lookahead_token(0).value {
                TokenValue::Number(n) => n,
                _ => unreachable!("caller verified Number token"),
            };
            self.advance();
            self.match_token(TokenKind::Rbracket)?;
            Ok(Ast::Index(num))
        }
    }

    fn parse_slice_expression(&mut self) -> Result<Ast, JmesPathError> {
        let mut parts: [Option<i64>; 3] = [None, None, None];
        let mut idx: usize = 0;
        let mut cur = self.current_kind();
        while cur != TokenKind::Rbracket && idx < 3 {
            if cur == TokenKind::Colon {
                idx += 1;
                if idx == 3 {
                    let t = self.lookahead_token(0);
                    return Err(self.parse_error_for_token(t, "syntax error"));
                }
                self.advance();
            } else if cur == TokenKind::Number {
                let num = match self.lookahead_token(0).value {
                    TokenValue::Number(n) => n,
                    _ => unreachable!(),
                };
                parts[idx] = Some(num);
                self.advance();
            } else {
                let t = self.lookahead_token(0);
                return Err(self.parse_error_for_token(t, "syntax error"));
            }
            cur = self.current_kind();
        }
        self.match_token(TokenKind::Rbracket)?;
        Ok(Ast::Slice {
            start: parts[0],
            stop: parts[1],
            step: parts[2],
        })
    }

    fn project_if_slice(&mut self, left: Ast, right: Ast) -> Result<Ast, JmesPathError> {
        let is_slice = matches!(right, Ast::Slice { .. });
        let index_expr = Ast::IndexExpression(vec![left, right]);
        if is_slice {
            let rhs = self.parse_projection_rhs(binding_power(TokenKind::Star))?;
            Ok(Ast::Projection {
                left: Box::new(index_expr),
                right: Box::new(rhs),
            })
        } else {
            Ok(index_expr)
        }
    }

    fn parse_comparator(
        &mut self,
        left: Ast,
        op: Comparator,
        kind: TokenKind,
    ) -> Result<Ast, JmesPathError> {
        let right = self.expression(binding_power(kind))?;
        Ok(Ast::Comparator {
            op,
            left: Box::new(left),
            right: Box::new(right),
        })
    }

    fn parse_multi_select_list(&mut self) -> Result<Ast, JmesPathError> {
        let mut expressions = Vec::new();
        loop {
            let expr = self.expression(0)?;
            expressions.push(expr);
            if self.current_kind() == TokenKind::Rbracket {
                break;
            }
            self.match_token(TokenKind::Comma)?;
        }
        self.match_token(TokenKind::Rbracket)?;
        Ok(Ast::MultiSelectList(expressions))
    }

    fn parse_multi_select_hash(&mut self) -> Result<Ast, JmesPathError> {
        let mut pairs = Vec::new();
        loop {
            let key_token = self.tokens[self.index].clone();
            self.match_multiple_tokens(&[
                TokenKind::QuotedIdentifier,
                TokenKind::UnquotedIdentifier,
            ])?;
            let key_name = match key_token.value {
                TokenValue::Str(s) => s,
                _ => unreachable!("identifier token always holds Str value"),
            };
            self.match_token(TokenKind::Colon)?;
            let value = self.expression(0)?;
            pairs.push((key_name, value));
            match self.current_kind() {
                TokenKind::Comma => {
                    self.match_token(TokenKind::Comma)?;
                }
                TokenKind::Rbrace => {
                    self.match_token(TokenKind::Rbrace)?;
                    break;
                }
                _ => {}
            }
        }
        Ok(Ast::MultiSelectDict(pairs))
    }

    fn parse_projection_rhs(&mut self, rbp: u8) -> Result<Ast, JmesPathError> {
        let cur = self.current_kind();
        if binding_power(cur) < PROJECTION_STOP {
            Ok(Ast::Identity)
        } else if cur == TokenKind::Lbracket || cur == TokenKind::Filter {
            self.expression(rbp)
        } else if cur == TokenKind::Dot {
            self.match_token(TokenKind::Dot)?;
            self.parse_dot_rhs(rbp)
        } else {
            let t = self.lookahead_token(0);
            Err(self.parse_error_for_token(t, "syntax error"))
        }
    }

    fn parse_dot_rhs(&mut self, rbp: u8) -> Result<Ast, JmesPathError> {
        match self.current_kind() {
            TokenKind::QuotedIdentifier | TokenKind::UnquotedIdentifier | TokenKind::Star => {
                self.expression(rbp)
            }
            TokenKind::Lbracket => {
                self.match_token(TokenKind::Lbracket)?;
                self.parse_multi_select_list()
            }
            TokenKind::Lbrace => {
                self.match_token(TokenKind::Lbrace)?;
                self.parse_multi_select_hash()
            }
            _ => {
                let t = self.lookahead_token(0);
                let msg = format!(
                    "Expecting: ['quoted_identifier', 'unquoted_identifier', 'lbracket', 'lbrace'], got: {}",
                    t.kind.as_str()
                );
                Err(self.parse_error_for_token(t, &msg))
            }
        }
    }

    fn match_token(&mut self, expected: TokenKind) -> Result<(), JmesPathError> {
        if self.current_kind() == expected {
            self.advance();
            Ok(())
        } else {
            let t = self.tokens[self.index].clone();
            Err(self.parse_error_maybe_eof(expected.as_str(), &t))
        }
    }

    fn match_multiple_tokens(&mut self, allowed: &[TokenKind]) -> Result<(), JmesPathError> {
        if allowed.contains(&self.current_kind()) {
            self.advance();
            Ok(())
        } else {
            let t = self.tokens[self.index].clone();
            let expected = format!(
                "[{}]",
                allowed
                    .iter()
                    .map(|k| format!("'{}'", k.as_str()))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            Err(self.parse_error_maybe_eof(&expected, &t))
        }
    }

    fn parse_error_for_token(&self, token: &Token, reason: &str) -> JmesPathError {
        JmesPathError::Parse {
            position: token.start,
            token_value: token.value.display_str(),
            token_type: token.kind.as_str().to_string(),
            message: reason.to_string(),
            expression: Some(self.expression.to_string()),
        }
    }

    fn parse_error_maybe_eof(&self, expected: &str, token: &Token) -> JmesPathError {
        if token.kind == TokenKind::Eof {
            JmesPathError::IncompleteExpression {
                position: self.expression.chars().count(),
                expression: self.expression.to_string(),
            }
        } else {
            JmesPathError::Parse {
                position: token.start,
                token_value: token.value.display_str(),
                token_type: token.kind.as_str().to_string(),
                message: format!("Expecting: {expected}, got: {}", token.kind.as_str()),
                expression: Some(self.expression.to_string()),
            }
        }
    }
}

/// Parse a JMESPath expression string into a pure-Rust `Ast`.
pub fn parse(expression: &str) -> Result<ParseOutput, JmesPathError> {
    let lexed = tokenize(expression)?;
    let mut parser = Parser::new(expression, lexed.tokens);
    let ast = parser.parse_root()?;
    Ok(ParseOutput {
        ast,
        had_deprecated_literal: lexed.had_deprecated_literal,
    })
}
