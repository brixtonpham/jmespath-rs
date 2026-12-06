use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

use crate::ast::{is_json_integer_str, Ast, Comparator};
use crate::error::JmesPathError;

/// Zero-copy borrowed JSON value deserialized directly from `&'de [u8]` via `serde_json`.
///
/// Unescaped strings borrow directly from the input buffer (`Cow::Borrowed(&'de str)`) with
/// zero heap allocation, and small JSON objects (<= 32 keys) avoid hash-table allocation.
#[derive(Debug, Clone)]
enum BVal<'de> {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    BigInt(Cow<'de, str>),
    Float(f64),
    Str(Cow<'de, str>),
    Array(Vec<BVal<'de>>),
    SmallObject(Vec<(Cow<'de, str>, BVal<'de>)>),
    LargeObject(Map<String, Value>),
}

const SMALL_OBJ_THRESHOLD: usize = 32;
const SERDE_JSON_NUMBER_TOKEN: &str = "$serde_json::private::Number";

impl<'de> BVal<'de> {
    fn into_value(self) -> Value {
        match self {
            BVal::Null => Value::Null,
            BVal::Bool(b) => Value::Bool(b),
            BVal::Int(i) => Value::Number(Number::from(i)),
            BVal::Uint(u) => Value::Number(Number::from(u)),
            BVal::BigInt(s) => s
                .parse::<Number>()
                .map(Value::Number)
                .unwrap_or(Value::Null),
            BVal::Float(f) => Number::from_f64(f)
                .map(Value::Number)
                .unwrap_or(Value::Null),
            BVal::Str(s) => Value::String(s.into_owned()),
            BVal::Array(arr) => Value::Array(arr.into_iter().map(BVal::into_value).collect()),
            BVal::SmallObject(pairs) => {
                let mut map = Map::with_capacity(pairs.len());
                for (k, v) in pairs {
                    map.insert(k.into_owned(), v.into_value());
                }
                Value::Object(map)
            }
            BVal::LargeObject(map) => Value::Object(map),
        }
    }

    fn to_value_cloned(&self) -> Value {
        match self {
            BVal::Null => Value::Null,
            BVal::Bool(b) => Value::Bool(*b),
            BVal::Int(i) => Value::Number(Number::from(*i)),
            BVal::Uint(u) => Value::Number(Number::from(*u)),
            BVal::BigInt(s) => s
                .as_ref()
                .parse::<Number>()
                .map(Value::Number)
                .unwrap_or(Value::Null),
            BVal::Float(f) => Number::from_f64(*f)
                .map(Value::Number)
                .unwrap_or(Value::Null),
            BVal::Str(s) => Value::String(s.as_ref().to_string()),
            BVal::Array(arr) => Value::Array(arr.iter().map(BVal::to_value_cloned).collect()),
            BVal::SmallObject(pairs) => {
                let mut map = Map::with_capacity(pairs.len());
                for (k, v) in pairs {
                    map.insert(k.as_ref().to_string(), v.to_value_cloned());
                }
                Value::Object(map)
            }
            BVal::LargeObject(map) => Value::Object(map.clone()),
        }
    }
}

struct BorrowedStr<'de>(Cow<'de, str>);

impl<'de> Deserialize<'de> for BorrowedStr<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StrVis;
        impl<'de> Visitor<'de> for StrVis {
            type Value = BorrowedStr<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON string")
            }
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Borrowed(v)))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(v.to_string())))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(v)))
            }
        }
        deserializer.deserialize_str(StrVis)
    }
}

impl<'de> Deserialize<'de> for BVal<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BValVisitor;
        impl<'de> Visitor<'de> for BValVisitor {
            type Value = BVal<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any valid JSON value")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(BVal::Bool(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(BVal::Int(v))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                if v <= i64::MAX as u64 {
                    Ok(BVal::Int(v as i64))
                } else {
                    Ok(BVal::Uint(v))
                }
            }

            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> {
                Ok(BVal::Float(v))
            }

            fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(BVal::Str(Cow::Borrowed(v)))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(BVal::Str(Cow::Owned(v.to_string())))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(BVal::Str(Cow::Owned(v)))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(BVal::Null)
            }

            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(BVal::Null)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut vec = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(64));
                while let Some(elem) = seq.next_element()? {
                    vec.push(elem);
                }
                Ok(BVal::Array(vec))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let Some(BorrowedStr(first_key)) = map.next_key::<BorrowedStr<'de>>()? else {
                    return Ok(BVal::SmallObject(Vec::new()));
                };
                if first_key.as_ref() == SERDE_JSON_NUMBER_TOKEN {
                    let BorrowedStr(raw) = map.next_value::<BorrowedStr<'de>>()?;
                    if is_json_integer_str(raw.as_ref()) {
                        if let Ok(i) = raw.parse::<i64>() {
                            return Ok(BVal::Int(i));
                        }
                        if let Ok(u) = raw.parse::<u64>() {
                            return Ok(BVal::Uint(u));
                        }
                        return Ok(BVal::BigInt(raw));
                    }
                    let f = raw
                        .parse::<f64>()
                        .map_err(|_| de::Error::custom("invalid JSON number"))?;
                    if !f.is_finite() {
                        return Err(de::Error::custom("number out of range"));
                    }
                    return Ok(BVal::Float(f));
                }

                let first_val: BVal<'de> = map.next_value()?;
                let mut pairs: Vec<(Cow<'de, str>, BVal<'de>)> = Vec::with_capacity(8);
                pairs.push((first_key, first_val));
                let mut large: Option<Map<String, Value>> = None;

                while let Some(BorrowedStr(key)) = map.next_key::<BorrowedStr<'de>>()? {
                    let val: BVal<'de> = map.next_value()?;
                    if let Some(ref mut lm) = large {
                        lm.insert(key.into_owned(), val.into_value());
                    } else if let Some(existing) =
                        pairs.iter_mut().find(|(k, _)| k.as_ref() == key.as_ref())
                    {
                        existing.1 = val;
                    } else if pairs.len() < SMALL_OBJ_THRESHOLD {
                        pairs.push((key, val));
                    } else {
                        let mut lm = Map::with_capacity(pairs.len() + 8);
                        for (k, v) in pairs.drain(..) {
                            lm.insert(k.into_owned(), v.into_value());
                        }
                        lm.insert(key.into_owned(), val.into_value());
                        large = Some(lm);
                    }
                }
                if let Some(lm) = large {
                    Ok(BVal::LargeObject(lm))
                } else {
                    Ok(BVal::SmallObject(pairs))
                }
            }
        }
        deserializer.deserialize_any(BValVisitor)
    }
}

static NULL_BVAL: BVal<'static> = BVal::Null;

/// Evaluation reference that avoids deep-cloning subtrees through projections, flattens,
/// filters, slices, and sorts.
#[derive(Clone)]
enum JVal<'a, 'de> {
    BRef(&'a BVal<'de>),
    VRef(&'a Value),
    Array(Vec<JVal<'a, 'de>>),
    Object(Vec<(Cow<'a, str>, JVal<'a, 'de>)>),
    Owned(Value),
}

impl<'a, 'de> JVal<'a, 'de> {
    fn null() -> Self {
        JVal::BRef(&NULL_BVAL)
    }

    fn is_null(&self) -> bool {
        match self {
            JVal::BRef(BVal::Null) => true,
            JVal::VRef(v) => v.is_null(),
            JVal::Owned(v) => v.is_null(),
            _ => false,
        }
    }

    fn is_false(&self) -> bool {
        match self {
            JVal::BRef(b) => match b {
                BVal::Null => true,
                BVal::Bool(v) => !*v,
                BVal::Str(s) => s.is_empty(),
                BVal::Array(a) => a.is_empty(),
                BVal::SmallObject(o) => o.is_empty(),
                BVal::LargeObject(m) => m.is_empty(),
                BVal::Int(_) | BVal::Uint(_) | BVal::BigInt(_) | BVal::Float(_) => false,
            },
            JVal::VRef(v) => val_is_false(v),
            JVal::Owned(v) => val_is_false(v),
            JVal::Array(a) => a.is_empty(),
            JVal::Object(o) => o.is_empty(),
        }
    }

    fn is_true(&self) -> bool {
        !self.is_false()
    }

    fn is_number(&self) -> bool {
        matches!(
            self,
            JVal::BRef(BVal::Int(_) | BVal::Uint(_) | BVal::BigInt(_) | BVal::Float(_))
                | JVal::VRef(Value::Number(_))
                | JVal::Owned(Value::Number(_))
        )
    }

    fn is_string(&self) -> bool {
        matches!(
            self,
            JVal::BRef(BVal::Str(_)) | JVal::VRef(Value::String(_)) | JVal::Owned(Value::String(_))
        )
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            JVal::BRef(BVal::Str(s)) => Some(s.as_ref()),
            JVal::VRef(Value::String(s)) | JVal::Owned(Value::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_num(&self) -> Option<NumKind<'_>> {
        match self {
            JVal::BRef(BVal::Int(i)) => Some(NumKind::Int(*i)),
            JVal::BRef(BVal::Uint(u)) => Some(NumKind::Uint(*u)),
            JVal::BRef(BVal::BigInt(s)) => Some(NumKind::BigInt(s.as_ref())),
            JVal::BRef(BVal::Float(f)) => Some(NumKind::Float(*f)),
            JVal::VRef(Value::Number(n)) | JVal::Owned(Value::Number(n)) => {
                if let Some(i) = n.as_i64() {
                    Some(NumKind::Int(i))
                } else if let Some(u) = n.as_u64() {
                    Some(NumKind::Uint(u))
                } else if is_json_integer_str(n.as_str()) {
                    Some(NumKind::BigInt(n.as_str()))
                } else {
                    n.as_f64().map(NumKind::Float)
                }
            }
            _ => None,
        }
    }

    fn jmespath_type(&self) -> &'static str {
        match self {
            JVal::BRef(b) => match b {
                BVal::Null => "null",
                BVal::Bool(_) => "boolean",
                BVal::Int(_) | BVal::Uint(_) | BVal::BigInt(_) | BVal::Float(_) => "number",
                BVal::Str(_) => "string",
                BVal::Array(_) => "array",
                BVal::SmallObject(_) | BVal::LargeObject(_) => "object",
            },
            JVal::VRef(v) => val_jmespath_type(v),
            JVal::Owned(v) => val_jmespath_type(v),
            JVal::Array(_) => "array",
            JVal::Object(_) => "object",
        }
    }

    fn into_value(self) -> Value {
        match self {
            JVal::BRef(b) => b.to_value_cloned(),
            JVal::VRef(v) => v.clone(),
            JVal::Owned(v) => v,
            JVal::Array(items) => Value::Array(items.into_iter().map(JVal::into_value).collect()),
            JVal::Object(pairs) => {
                let mut map = Map::with_capacity(pairs.len());
                for (k, v) in pairs {
                    map.insert(k.into_owned(), v.into_value());
                }
                Value::Object(map)
            }
        }
    }

    fn to_value_cloned(&self) -> Value {
        match self {
            JVal::BRef(b) => b.to_value_cloned(),
            JVal::VRef(v) => (*v).clone(),
            JVal::Owned(v) => v.clone(),
            JVal::Array(items) => Value::Array(items.iter().map(JVal::to_value_cloned).collect()),
            JVal::Object(pairs) => {
                let mut map = Map::with_capacity(pairs.len());
                for (k, v) in pairs {
                    map.insert(k.as_ref().to_string(), v.to_value_cloned());
                }
                Value::Object(map)
            }
        }
    }

    fn get_field(&self, name: &str) -> JVal<'a, 'de> {
        match self {
            JVal::BRef(BVal::SmallObject(pairs)) => {
                for (k, v) in pairs {
                    if k.as_ref() == name {
                        return JVal::BRef(v);
                    }
                }
                JVal::null()
            }
            JVal::BRef(BVal::LargeObject(map)) => match map.get(name) {
                Some(v) => JVal::VRef(v),
                None => JVal::null(),
            },
            JVal::VRef(Value::Object(map)) => match map.get(name) {
                Some(v) => JVal::VRef(v),
                None => JVal::null(),
            },
            JVal::Owned(Value::Object(map)) => match map.get(name) {
                Some(v) => JVal::Owned(v.clone()),
                None => JVal::null(),
            },
            JVal::Object(pairs) => {
                for (k, v) in pairs.iter().rev() {
                    if k.as_ref() == name {
                        return v.clone();
                    }
                }
                JVal::null()
            }
            _ => JVal::null(),
        }
    }

    fn get_index(&self, idx: i64) -> JVal<'a, 'de> {
        match self {
            JVal::BRef(BVal::Array(arr)) => resolve_idx(arr.len(), idx)
                .map(|p| JVal::BRef(&arr[p]))
                .unwrap_or_else(JVal::null),
            JVal::VRef(Value::Array(arr)) => resolve_idx(arr.len(), idx)
                .map(|p| JVal::VRef(&arr[p]))
                .unwrap_or_else(JVal::null),
            JVal::Owned(Value::Array(arr)) => resolve_idx(arr.len(), idx)
                .map(|p| JVal::Owned(arr[p].clone()))
                .unwrap_or_else(JVal::null),
            JVal::Array(arr) => resolve_idx(arr.len(), idx)
                .map(|p| arr[p].clone())
                .unwrap_or_else(JVal::null),
            _ => JVal::null(),
        }
    }

    fn into_array_elems(self) -> Option<Vec<JVal<'a, 'de>>> {
        match self {
            JVal::BRef(BVal::Array(arr)) => Some(arr.iter().map(JVal::BRef).collect()),
            JVal::VRef(Value::Array(arr)) => Some(arr.iter().map(JVal::VRef).collect()),
            JVal::Owned(Value::Array(arr)) => Some(arr.into_iter().map(JVal::Owned).collect()),
            JVal::Array(arr) => Some(arr),
            _ => None,
        }
    }

    fn array_elems_ref(&self) -> Option<Vec<JVal<'a, 'de>>> {
        match self {
            JVal::BRef(BVal::Array(arr)) => Some(arr.iter().map(JVal::BRef).collect()),
            JVal::VRef(Value::Array(arr)) => Some(arr.iter().map(JVal::VRef).collect()),
            JVal::Owned(Value::Array(arr)) => Some(arr.iter().cloned().map(JVal::Owned).collect()),
            JVal::Array(arr) => Some(arr.clone()),
            _ => None,
        }
    }

    fn into_object_values(self) -> Option<Vec<JVal<'a, 'de>>> {
        match self {
            JVal::BRef(BVal::SmallObject(pairs)) => {
                Some(pairs.iter().map(|(_, v)| JVal::BRef(v)).collect())
            }
            JVal::BRef(BVal::LargeObject(map)) => Some(map.values().map(JVal::VRef).collect()),
            JVal::VRef(Value::Object(map)) => Some(map.values().map(JVal::VRef).collect()),
            JVal::Owned(Value::Object(map)) => {
                Some(map.into_iter().map(|(_, v)| JVal::Owned(v)).collect())
            }
            JVal::Object(pairs) => Some(pairs.into_iter().map(|(_, v)| v).collect()),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
enum NumKind<'a> {
    Int(i64),
    Uint(u64),
    BigInt(&'a str),
    Float(f64),
}

fn cmp_decimal_int_strs(a: &str, b: &str) -> Ordering {
    let (a_neg, a_digits) = match a.strip_prefix('-') {
        Some(d) => (true, d),
        None => (false, a),
    };
    let (b_neg, b_digits) = match b.strip_prefix('-') {
        Some(d) => (true, d),
        None => (false, b),
    };
    match (a_neg, b_neg) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a_digits
            .len()
            .cmp(&b_digits.len())
            .then_with(|| a_digits.cmp(b_digits)),
        (true, true) => b_digits
            .len()
            .cmp(&a_digits.len())
            .then_with(|| b_digits.cmp(a_digits)),
    }
}

impl<'a> NumKind<'a> {
    fn as_f64(self) -> f64 {
        match self {
            NumKind::Int(i) => i as f64,
            NumKind::Uint(u) => u as f64,
            NumKind::BigInt(s) => s.parse::<f64>().unwrap_or(f64::NAN),
            NumKind::Float(f) => f,
        }
    }

    fn eq(self, other: NumKind<'_>) -> bool {
        match (self, other) {
            (NumKind::Int(a), NumKind::Int(b)) => a == b,
            (NumKind::Uint(a), NumKind::Uint(b)) => a == b,
            (NumKind::Int(a), NumKind::Uint(b)) => a >= 0 && (a as u64) == b,
            (NumKind::Uint(a), NumKind::Int(b)) => b >= 0 && a == (b as u64),
            (NumKind::BigInt(a), NumKind::BigInt(b)) => {
                cmp_decimal_int_strs(a, b) == Ordering::Equal
            }
            (NumKind::BigInt(_), NumKind::Int(_) | NumKind::Uint(_))
            | (NumKind::Int(_) | NumKind::Uint(_), NumKind::BigInt(_)) => false,
            _ => self.as_f64() == other.as_f64(),
        }
    }

    fn cmp(self, other: NumKind<'_>) -> Option<Ordering> {
        match (self, other) {
            (NumKind::Int(a), NumKind::Int(b)) => Some(a.cmp(&b)),
            (NumKind::Uint(a), NumKind::Uint(b)) => Some(a.cmp(&b)),
            (NumKind::Int(a), NumKind::Uint(b)) => {
                if a < 0 {
                    Some(Ordering::Less)
                } else {
                    Some((a as u64).cmp(&b))
                }
            }
            (NumKind::Uint(a), NumKind::Int(b)) => {
                if b < 0 {
                    Some(Ordering::Greater)
                } else {
                    Some(a.cmp(&(b as u64)))
                }
            }
            (NumKind::BigInt(a), NumKind::BigInt(b)) => Some(cmp_decimal_int_strs(a, b)),
            (NumKind::BigInt(a), NumKind::Int(_) | NumKind::Uint(_)) => {
                if a.starts_with('-') {
                    Some(Ordering::Less)
                } else {
                    Some(Ordering::Greater)
                }
            }
            (NumKind::Int(_) | NumKind::Uint(_), NumKind::BigInt(b)) => {
                if b.starts_with('-') {
                    Some(Ordering::Greater)
                } else {
                    Some(Ordering::Less)
                }
            }
            _ => self.as_f64().partial_cmp(&other.as_f64()),
        }
    }
}

fn resolve_idx(len: usize, idx: i64) -> Option<usize> {
    let len_i = len as i128;
    let mut pos = idx as i128;
    if pos < 0 {
        pos += len_i;
    }
    if pos < 0 || pos >= len_i {
        None
    } else {
        Some(pos as usize)
    }
}

/// Parse raw UTF-8 JSON bytes into a zero-copy borrowed DOM and evaluate the JMESPath AST.
pub fn eval_json_bytes(ast: &Ast, json_bytes: &[u8]) -> Result<Value, JmesPathError> {
    let dom: BVal<'_> =
        serde_json::from_slice(json_bytes).map_err(|e| JmesPathError::InvalidValue {
            message: format!("Invalid JSON input: {e}"),
        })?;
    Ok(eval_jval(ast, &JVal::BRef(&dom))?.into_value())
}

/// Evaluate a parsed JMESPath AST directly against a `serde_json::Value`.
pub fn eval_json(ast: &Ast, value: &Value) -> Result<Value, JmesPathError> {
    Ok(eval_jval(ast, &JVal::VRef(value))?.into_value())
}

fn eval_jval<'a, 'de>(ast: &'a Ast, value: &JVal<'a, 'de>) -> Result<JVal<'a, 'de>, JmesPathError> {
    match ast {
        Ast::Field(name) => Ok(value.get_field(name)),
        Ast::Subexpression(children) => {
            if children.is_empty() {
                return Ok(value.clone());
            }
            let mut cur = eval_jval(&children[0], value)?;
            for child in &children[1..] {
                cur = eval_jval(child, &cur)?;
            }
            Ok(cur)
        }
        Ast::Index(idx) => Ok(value.get_index(*idx)),
        Ast::IndexExpression(children) => {
            if children.is_empty() {
                return Ok(value.clone());
            }
            let mut cur = eval_jval(&children[0], value)?;
            for child in &children[1..] {
                cur = eval_jval(child, &cur)?;
            }
            Ok(cur)
        }
        Ast::Slice { start, stop, step } => {
            let step_val = step.unwrap_or(1);
            if step_val == 0 {
                return Err(JmesPathError::InvalidValue {
                    message: "slice step cannot be zero".to_string(),
                });
            }
            match value {
                JVal::BRef(BVal::Array(arr)) => {
                    let idxs = slice_indices(arr.len(), *start, *stop, step_val);
                    Ok(JVal::Array(
                        idxs.into_iter().map(|i| JVal::BRef(&arr[i])).collect(),
                    ))
                }
                JVal::VRef(Value::Array(arr)) => {
                    let idxs = slice_indices(arr.len(), *start, *stop, step_val);
                    Ok(JVal::Array(
                        idxs.into_iter().map(|i| JVal::VRef(&arr[i])).collect(),
                    ))
                }
                JVal::Owned(Value::Array(arr)) => {
                    let idxs = slice_indices(arr.len(), *start, *stop, step_val);
                    Ok(JVal::Array(
                        idxs.into_iter()
                            .map(|i| JVal::Owned(arr[i].clone()))
                            .collect(),
                    ))
                }
                JVal::Array(arr) => {
                    let idxs = slice_indices(arr.len(), *start, *stop, step_val);
                    Ok(JVal::Array(
                        idxs.into_iter().map(|i| arr[i].clone()).collect(),
                    ))
                }
                _ => Ok(JVal::null()),
            }
        }
        Ast::Projection { left, right } => {
            let base = eval_jval(left, value)?;
            let Some(elems) = base.into_array_elems() else {
                return Ok(JVal::null());
            };
            let is_ident = matches!(right.as_ref(), Ast::Identity);
            let mut collected = Vec::with_capacity(elems.len());
            for elem in elems {
                if is_ident {
                    if !elem.is_null() {
                        collected.push(elem);
                    }
                } else {
                    let current = eval_jval(right, &elem)?;
                    if !current.is_null() {
                        collected.push(current);
                    }
                }
            }
            Ok(JVal::Array(collected))
        }
        Ast::ValueProjection { left, right } => {
            let base = eval_jval(left, value)?;
            let Some(vals) = base.into_object_values() else {
                return Ok(JVal::null());
            };
            let is_ident = matches!(right.as_ref(), Ast::Identity);
            let mut collected = Vec::with_capacity(vals.len());
            for elem in vals {
                if is_ident {
                    if !elem.is_null() {
                        collected.push(elem);
                    }
                } else {
                    let current = eval_jval(right, &elem)?;
                    if !current.is_null() {
                        collected.push(current);
                    }
                }
            }
            Ok(JVal::Array(collected))
        }
        Ast::FilterProjection {
            left,
            right,
            condition,
        } => {
            let base = eval_jval(left, value)?;
            let Some(elems) = base.into_array_elems() else {
                return Ok(JVal::null());
            };
            let is_ident = matches!(right.as_ref(), Ast::Identity);
            let mut collected = Vec::new();
            for elem in elems {
                let cond_val = eval_jval(condition, &elem)?;
                if cond_val.is_true() {
                    if is_ident {
                        if !elem.is_null() {
                            collected.push(elem);
                        }
                    } else {
                        let current = eval_jval(right, &elem)?;
                        if !current.is_null() {
                            collected.push(current);
                        }
                    }
                }
            }
            Ok(JVal::Array(collected))
        }
        Ast::Flatten(inner) => {
            let base = eval_jval(inner, value)?;
            let Some(elems) = base.into_array_elems() else {
                return Ok(JVal::null());
            };
            let mut merged = Vec::with_capacity(elems.len());
            for elem in elems {
                match elem {
                    JVal::BRef(BVal::Array(nested)) => {
                        merged.extend(nested.iter().map(JVal::BRef));
                    }
                    JVal::VRef(Value::Array(nested)) => {
                        merged.extend(nested.iter().map(JVal::VRef));
                    }
                    JVal::Owned(Value::Array(nested)) => {
                        merged.extend(nested.into_iter().map(JVal::Owned));
                    }
                    JVal::Array(nested) => merged.extend(nested),
                    other => merged.push(other),
                }
            }
            Ok(JVal::Array(merged))
        }
        Ast::Identity | Ast::Current => Ok(value.clone()),
        Ast::Literal(lit) => Ok(JVal::VRef(lit)),
        Ast::MultiSelectList(children) => {
            if value.is_null() {
                return Ok(JVal::null());
            }
            let mut collected = Vec::with_capacity(children.len());
            for child in children {
                collected.push(eval_jval(child, value)?);
            }
            Ok(JVal::Array(collected))
        }
        Ast::MultiSelectDict(pairs) => {
            if value.is_null() {
                return Ok(JVal::null());
            }
            let mut collected = Vec::with_capacity(pairs.len());
            for (k, node) in pairs {
                let v = eval_jval(node, value)?;
                collected.push((Cow::Borrowed(k.as_str()), v));
            }
            Ok(JVal::Object(collected))
        }
        Ast::Or { left, right } => {
            let matched = eval_jval(left, value)?;
            if matched.is_false() {
                eval_jval(right, value)
            } else {
                Ok(matched)
            }
        }
        Ast::And { left, right } => {
            let matched = eval_jval(left, value)?;
            if matched.is_false() {
                Ok(matched)
            } else {
                eval_jval(right, value)
            }
        }
        Ast::Not(inner) => {
            let res = eval_jval(inner, value)?;
            Ok(JVal::Owned(Value::Bool(res.is_false())))
        }
        Ast::Pipe { left, right } => {
            let lhs = eval_jval(left, value)?;
            eval_jval(right, &lhs)
        }
        Ast::Comparator { op, left, right } => {
            let lhs = eval_jval(left, value)?;
            let rhs = eval_jval(right, value)?;
            match op {
                Comparator::Eq => Ok(JVal::Owned(Value::Bool(jval_eq(&lhs, &rhs)))),
                Comparator::Ne => Ok(JVal::Owned(Value::Bool(!jval_eq(&lhs, &rhs)))),
                Comparator::Lt | Comparator::Lte | Comparator::Gt | Comparator::Gte => {
                    match jval_ord(&lhs, &rhs) {
                        Some(ord) => {
                            let res = match op {
                                Comparator::Lt => ord == Ordering::Less,
                                Comparator::Lte => ord != Ordering::Greater,
                                Comparator::Gt => ord == Ordering::Greater,
                                Comparator::Gte => ord != Ordering::Less,
                                _ => unreachable!(),
                            };
                            Ok(JVal::Owned(Value::Bool(res)))
                        }
                        None => Ok(JVal::null()),
                    }
                }
            }
        }
        Ast::Function { name, args } => eval_json_function(name, args, value),
        Ast::Expref(_) => Err(JmesPathError::InvalidValue {
            message: "Expression reference cannot be evaluated directly".to_string(),
        }),
    }
}

/// Slice helper matching Python / JMESPath slice semantics exactly.
pub fn slice_indices(len: usize, start: Option<i64>, stop: Option<i64>, step: i64) -> Vec<usize> {
    let len_i = len as i128;
    let step_i = step as i128;
    let mut out = Vec::new();
    if step_i > 0 {
        let s = match start {
            None => 0,
            Some(v) => {
                let mut x = v as i128;
                if x < 0 {
                    x += len_i;
                }
                x.clamp(0, len_i)
            }
        };
        let e = match stop {
            None => len_i,
            Some(v) => {
                let mut x = v as i128;
                if x < 0 {
                    x += len_i;
                }
                x.clamp(0, len_i)
            }
        };
        let mut i = s;
        while i < e {
            out.push(i as usize);
            i += step_i;
        }
    } else {
        let s = match start {
            None => len_i - 1,
            Some(v) => {
                let mut x = v as i128;
                if x < 0 {
                    x += len_i;
                }
                x.clamp(-1, len_i - 1)
            }
        };
        let e = match stop {
            None => -1,
            Some(v) => {
                let mut x = v as i128;
                if x < 0 {
                    x += len_i;
                }
                x.clamp(-1, len_i - 1)
            }
        };
        let mut i = s;
        while i > e {
            out.push(i as usize);
            i += step_i;
        }
    }
    out
}

fn val_is_false(val: &Value) -> bool {
    match val {
        Value::Null => true,
        Value::Bool(b) => !*b,
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(m) => m.is_empty(),
        Value::Number(_) => false,
    }
}

fn val_jmespath_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn json_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => {
            if let (Some(xi), Some(yi)) = (x.as_i64(), y.as_i64()) {
                xi == yi
            } else if let (Some(xu), Some(yu)) = (x.as_u64(), y.as_u64()) {
                xu == yu
            } else if is_json_integer_str(x.as_str()) && is_json_integer_str(y.as_str()) {
                cmp_decimal_int_strs(x.as_str(), y.as_str()) == Ordering::Equal
            } else if let (Some(xf), Some(yf)) = (x.as_f64(), y.as_f64()) {
                xf == yf
            } else {
                false
            }
        }
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(l, r)| json_eq(l, r))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|yv| json_eq(v, yv)))
        }
        _ => false,
    }
}

fn jval_eq(a: &JVal<'_, '_>, b: &JVal<'_, '_>) -> bool {
    if a.is_null() || b.is_null() {
        return a.is_null() && b.is_null();
    }
    if let (Some(sa), Some(sb)) = (a.as_str(), b.as_str()) {
        return sa == sb;
    }
    if let (Some(na), Some(nb)) = (a.as_num(), b.as_num()) {
        return na.eq(nb);
    }
    match (a, b) {
        (JVal::BRef(BVal::Bool(x)), JVal::BRef(BVal::Bool(y))) => x == y,
        (JVal::BRef(BVal::Bool(x)), JVal::VRef(Value::Bool(y)))
        | (JVal::BRef(BVal::Bool(x)), JVal::Owned(Value::Bool(y)))
        | (JVal::VRef(Value::Bool(x)), JVal::BRef(BVal::Bool(y)))
        | (JVal::Owned(Value::Bool(x)), JVal::BRef(BVal::Bool(y))) => x == y,
        _ => {
            if a.jmespath_type() != b.jmespath_type() {
                return false;
            }
            json_eq(&a.to_value_cloned(), &b.to_value_cloned())
        }
    }
}

fn jval_ord(a: &JVal<'_, '_>, b: &JVal<'_, '_>) -> Option<Ordering> {
    if let (Some(x), Some(y)) = (a.as_num(), b.as_num()) {
        return x.cmp(y);
    }
    if let (Some(x), Some(y)) = (a.as_str(), b.as_str()) {
        return Some(x.cmp(y));
    }
    None
}

fn check_arity(name: &str, expected: usize, actual: usize) -> Result<(), JmesPathError> {
    if actual != expected {
        return Err(JmesPathError::Arity {
            expected,
            actual,
            function_name: name.to_string(),
        });
    }
    Ok(())
}

fn check_variadic_arity(name: &str, min: usize, actual: usize) -> Result<(), JmesPathError> {
    if actual < min {
        return Err(JmesPathError::VariadicArity {
            expected: min,
            actual,
            function_name: name.to_string(),
        });
    }
    Ok(())
}

fn type_err(name: &str, val: &JVal<'_, '_>, expected: &[&str]) -> JmesPathError {
    JmesPathError::TypeError {
        function_name: name.to_string(),
        current_value: val.to_value_cloned().to_string(),
        actual_type: val.jmespath_type().to_string(),
        expected_types: expected.iter().map(|s| (*s).to_string()).collect(),
    }
}

enum JsonArg<'a, 'de> {
    Val(JVal<'a, 'de>),
    Expref(&'a Ast),
}

impl<'a, 'de> JsonArg<'a, 'de> {
    fn as_val(&self, fn_name: &str, expected: &[&str]) -> Result<&JVal<'a, 'de>, JmesPathError> {
        match self {
            JsonArg::Val(v) => Ok(v),
            JsonArg::Expref(_) => Err(JmesPathError::TypeError {
                function_name: fn_name.to_string(),
                current_value: "<expref>".to_string(),
                actual_type: "expref".to_string(),
                expected_types: expected.iter().map(|s| (*s).to_string()).collect(),
            }),
        }
    }

    fn as_expref(&self, fn_name: &str) -> Result<&'a Ast, JmesPathError> {
        match self {
            JsonArg::Expref(ast) => Ok(ast),
            JsonArg::Val(v) => Err(type_err(fn_name, v, &["expref"])),
        }
    }
}

fn eval_json_function<'a, 'de>(
    name: &str,
    args: &'a [Ast],
    value: &JVal<'a, 'de>,
) -> Result<JVal<'a, 'de>, JmesPathError> {
    let mut resolved = Vec::with_capacity(args.len());
    for arg in args {
        match arg {
            Ast::Expref(inner) => resolved.push(JsonArg::Expref(inner)),
            other => resolved.push(JsonArg::Val(eval_jval(other, value)?)),
        }
    }

    match name {
        "abs" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &["number"])?;
            let Some(n) = v.as_num() else {
                return Err(type_err(name, v, &["number"]));
            };
            let out = match n {
                NumKind::Int(i) => {
                    if let Some(a) = i.checked_abs() {
                        Value::Number(Number::from(a))
                    } else {
                        Value::Number(Number::from(i.unsigned_abs()))
                    }
                }
                NumKind::Uint(u) => Value::Number(Number::from(u)),
                NumKind::BigInt(s) => s
                    .strip_prefix('-')
                    .unwrap_or(s)
                    .parse::<Number>()
                    .map(Value::Number)
                    .unwrap_or(Value::Null),
                NumKind::Float(f) => Number::from_f64(f.abs())
                    .map(Value::Number)
                    .unwrap_or(Value::Null),
            };
            Ok(JVal::Owned(out))
        }
        "avg" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &["array-number"])?;
            let Some(arr) = v.array_elems_ref() else {
                return Err(type_err(name, v, &["array-number"]));
            };
            let mut sum = 0.0_f64;
            for item in &arr {
                let Some(n) = item.as_num() else {
                    return Err(type_err(name, item, &["array-number"]));
                };
                sum += n.as_f64();
            }
            if arr.is_empty() {
                Ok(JVal::null())
            } else {
                let avg = sum / (arr.len() as f64);
                Ok(JVal::Owned(
                    Number::from_f64(avg)
                        .map(Value::Number)
                        .unwrap_or(Value::Null),
                ))
            }
        }
        "contains" => {
            check_arity(name, 2, resolved.len())?;
            let subject = resolved[0].as_val(name, &["array", "string"])?;
            let needle = resolved[1].as_val(name, &[])?;
            if let Some(s) = subject.as_str() {
                let matched = needle.as_str().is_some_and(|sub| s.contains(sub));
                return Ok(JVal::Owned(Value::Bool(matched)));
            }
            if let Some(arr) = subject.array_elems_ref() {
                let matched = arr.iter().any(|item| jval_eq(item, needle));
                return Ok(JVal::Owned(Value::Bool(matched)));
            }
            Err(type_err(name, subject, &["array", "string"]))
        }
        "ceil" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &["number"])?;
            let Some(n) = v.as_num() else {
                return Err(type_err(name, v, &["number"]));
            };
            match n {
                NumKind::Int(_) | NumKind::Uint(_) | NumKind::BigInt(_) => Ok(v.clone()),
                NumKind::Float(f) => Ok(JVal::Owned(f64_to_int_json(f.ceil()))),
            }
        }
        "floor" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &["number"])?;
            let Some(n) = v.as_num() else {
                return Err(type_err(name, v, &["number"]));
            };
            match n {
                NumKind::Int(_) | NumKind::Uint(_) | NumKind::BigInt(_) => Ok(v.clone()),
                NumKind::Float(f) => Ok(JVal::Owned(f64_to_int_json(f.floor()))),
            }
        }
        "ends_with" => {
            check_arity(name, 2, resolved.len())?;
            let s = resolved[0].as_val(name, &["string"])?;
            let Some(s_str) = s.as_str() else {
                return Err(type_err(name, s, &["string"]));
            };
            let suffix = resolved[1].as_val(name, &["string"])?;
            let Some(suf_str) = suffix.as_str() else {
                return Err(type_err(name, suffix, &["string"]));
            };
            Ok(JVal::Owned(Value::Bool(s_str.ends_with(suf_str))))
        }
        "starts_with" => {
            check_arity(name, 2, resolved.len())?;
            let s = resolved[0].as_val(name, &["string"])?;
            let Some(s_str) = s.as_str() else {
                return Err(type_err(name, s, &["string"]));
            };
            let prefix = resolved[1].as_val(name, &["string"])?;
            let Some(pre_str) = prefix.as_str() else {
                return Err(type_err(name, prefix, &["string"]));
            };
            Ok(JVal::Owned(Value::Bool(s_str.starts_with(pre_str))))
        }
        "join" => {
            check_arity(name, 2, resolved.len())?;
            let sep = resolved[0].as_val(name, &["string"])?;
            let Some(sep_str) = sep.as_str() else {
                return Err(type_err(name, sep, &["string"]));
            };
            let arr_val = resolved[1].as_val(name, &["array-string"])?;
            let Some(arr) = arr_val.array_elems_ref() else {
                return Err(type_err(name, arr_val, &["array-string"]));
            };
            let mut parts = Vec::with_capacity(arr.len());
            for item in &arr {
                let Some(s) = item.as_str() else {
                    return Err(type_err(name, item, &["array-string"]));
                };
                parts.push(s);
            }
            Ok(JVal::Owned(Value::String(parts.join(sep_str))))
        }
        "keys" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &["object"])?;
            match v {
                JVal::BRef(BVal::SmallObject(pairs)) => Ok(JVal::Owned(Value::Array(
                    pairs
                        .iter()
                        .map(|(k, _)| Value::String(k.as_ref().to_string()))
                        .collect(),
                ))),
                JVal::BRef(BVal::LargeObject(map))
                | JVal::VRef(Value::Object(map))
                | JVal::Owned(Value::Object(map)) => Ok(JVal::Owned(Value::Array(
                    map.keys().map(|k| Value::String(k.clone())).collect(),
                ))),
                JVal::Object(pairs) => Ok(JVal::Owned(Value::Array(
                    pairs
                        .iter()
                        .map(|(k, _)| Value::String(k.as_ref().to_string()))
                        .collect(),
                ))),
                _ => Err(type_err(name, v, &["object"])),
            }
        }
        "values" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &["object"])?;
            match v {
                JVal::BRef(BVal::SmallObject(pairs)) => Ok(JVal::Array(
                    pairs.iter().map(|(_, val)| JVal::BRef(val)).collect(),
                )),
                JVal::BRef(BVal::LargeObject(map)) | JVal::VRef(Value::Object(map)) => {
                    Ok(JVal::Array(map.values().map(JVal::VRef).collect()))
                }
                JVal::Owned(Value::Object(map)) => Ok(JVal::Array(
                    map.values().cloned().map(JVal::Owned).collect(),
                )),
                JVal::Object(pairs) => Ok(JVal::Array(
                    pairs.iter().map(|(_, val)| val.clone()).collect(),
                )),
                _ => Err(type_err(name, v, &["object"])),
            }
        }
        "length" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &["string", "array", "object"])?;
            let len = match v {
                JVal::BRef(BVal::Str(s)) => s.chars().count(),
                JVal::VRef(Value::String(s)) | JVal::Owned(Value::String(s)) => s.chars().count(),
                JVal::BRef(BVal::Array(a)) => a.len(),
                JVal::VRef(Value::Array(a)) | JVal::Owned(Value::Array(a)) => a.len(),
                JVal::Array(a) => a.len(),
                JVal::BRef(BVal::SmallObject(m)) => m.len(),
                JVal::BRef(BVal::LargeObject(m))
                | JVal::VRef(Value::Object(m))
                | JVal::Owned(Value::Object(m)) => m.len(),
                JVal::Object(m) => m.len(),
                _ => return Err(type_err(name, v, &["string", "array", "object"])),
            };
            Ok(JVal::Owned(Value::Number(Number::from(len as u64))))
        }
        "map" => {
            check_arity(name, 2, resolved.len())?;
            let expref = resolved[0].as_expref(name)?;
            let arr_val = resolved[1].as_val(name, &["array"])?;
            let Some(arr) = arr_val.array_elems_ref() else {
                return Err(type_err(name, arr_val, &["array"]));
            };
            let mut out = Vec::with_capacity(arr.len());
            for elem in &arr {
                out.push(eval_jval(expref, elem)?);
            }
            Ok(JVal::Array(out))
        }
        "max" => eval_json_min_max(name, &resolved, true),
        "min" => eval_json_min_max(name, &resolved, false),
        "max_by" => eval_json_min_max_by(name, &resolved, true),
        "min_by" => eval_json_min_max_by(name, &resolved, false),
        "merge" => {
            check_variadic_arity(name, 1, resolved.len())?;
            let mut merged = Map::new();
            for arg in &resolved {
                let v = arg.as_val(name, &["object"])?;
                match v {
                    JVal::BRef(BVal::SmallObject(pairs)) => {
                        for (k, val) in pairs {
                            merged.insert(k.as_ref().to_string(), val.to_value_cloned());
                        }
                    }
                    JVal::BRef(BVal::LargeObject(map))
                    | JVal::VRef(Value::Object(map))
                    | JVal::Owned(Value::Object(map)) => {
                        for (k, val) in map {
                            merged.insert(k.clone(), val.clone());
                        }
                    }
                    JVal::Object(pairs) => {
                        for (k, val) in pairs {
                            merged.insert(k.as_ref().to_string(), val.to_value_cloned());
                        }
                    }
                    _ => return Err(type_err(name, v, &["object"])),
                }
            }
            Ok(JVal::Owned(Value::Object(merged)))
        }
        "not_null" => {
            check_variadic_arity(name, 1, resolved.len())?;
            for arg in &resolved {
                let v = arg.as_val(name, &[])?;
                if !v.is_null() {
                    return Ok(v.clone());
                }
            }
            Ok(JVal::null())
        }
        "reverse" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &["array", "string"])?;
            if let Some(s) = v.as_str() {
                return Ok(JVal::Owned(Value::String(s.chars().rev().collect())));
            }
            if let Some(mut arr) = v.array_elems_ref() {
                arr.reverse();
                return Ok(JVal::Array(arr));
            }
            Err(type_err(name, v, &["array", "string"]))
        }
        "sort" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &["array-string", "array-number"])?;
            let Some(mut arr) = v.array_elems_ref() else {
                return Err(type_err(name, v, &["array-string", "array-number"]));
            };
            if arr.is_empty() {
                return Ok(JVal::Array(Vec::new()));
            }
            let expect_num = if arr[0].is_number() {
                true
            } else if arr[0].is_string() {
                false
            } else {
                return Err(type_err(name, &arr[0], &["array-string", "array-number"]));
            };
            for item in &arr {
                let ok = if expect_num {
                    item.is_number()
                } else {
                    item.is_string()
                };
                if !ok {
                    return Err(type_err(name, item, &["array-string", "array-number"]));
                }
            }
            arr.sort_by(|a, b| jval_ord(a, b).unwrap_or(Ordering::Equal));
            Ok(JVal::Array(arr))
        }
        "sort_by" => {
            check_arity(name, 2, resolved.len())?;
            let arr_val = resolved[0].as_val(name, &["array"])?;
            let Some(arr) = arr_val.array_elems_ref() else {
                return Err(type_err(name, arr_val, &["array"]));
            };
            let expref = resolved[1].as_expref(name)?;
            if arr.is_empty() {
                return Ok(JVal::Array(Vec::new()));
            }
            let first_key = eval_jval(expref, &arr[0])?;
            let expect_num = if first_key.is_number() {
                true
            } else if first_key.is_string() {
                false
            } else {
                return Err(type_err(name, &first_key, &["string", "number"]));
            };
            let expected_slice = if expect_num {
                &["number"][..]
            } else {
                &["string"][..]
            };
            let mut keyed: Vec<(JVal<'a, 'de>, JVal<'a, 'de>)> = Vec::with_capacity(arr.len());
            let mut iter = arr.into_iter();
            let first_elem = iter.next().unwrap();
            keyed.push((first_key, first_elem));
            for elem in iter {
                let key = eval_jval(expref, &elem)?;
                let ok = if expect_num {
                    key.is_number()
                } else {
                    key.is_string()
                };
                if !ok {
                    return Err(type_err(name, &key, expected_slice));
                }
                keyed.push((key, elem));
            }
            keyed.sort_by(|(ka, _), (kb, _)| jval_ord(ka, kb).unwrap_or(Ordering::Equal));
            Ok(JVal::Array(keyed.into_iter().map(|(_, e)| e).collect()))
        }
        "sum" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &["array-number"])?;
            let Some(arr) = v.array_elems_ref() else {
                return Err(type_err(name, v, &["array-number"]));
            };
            let mut int_sum: i128 = 0;
            let mut float_sum: f64 = 0.0;
            let mut is_float = false;
            for item in &arr {
                let Some(n) = item.as_num() else {
                    return Err(type_err(name, item, &["array-number"]));
                };
                if !is_float {
                    match n {
                        NumKind::Int(i) => int_sum += i as i128,
                        NumKind::Uint(u) => int_sum += u as i128,
                        NumKind::BigInt(s) => {
                            if let Some(next) =
                                s.parse::<i128>().ok().and_then(|v| int_sum.checked_add(v))
                            {
                                int_sum = next;
                            } else {
                                is_float = true;
                                float_sum = (int_sum as f64) + n.as_f64();
                            }
                        }
                        NumKind::Float(f) => {
                            is_float = true;
                            float_sum = (int_sum as f64) + f;
                        }
                    }
                } else {
                    float_sum += n.as_f64();
                }
            }
            let out = if is_float {
                Number::from_f64(float_sum)
                    .map(Value::Number)
                    .unwrap_or(Value::Null)
            } else if let Ok(i) = i64::try_from(int_sum) {
                Value::Number(Number::from(i))
            } else if let Ok(u) = u64::try_from(int_sum) {
                Value::Number(Number::from(u))
            } else {
                int_sum
                    .to_string()
                    .parse::<Number>()
                    .map(Value::Number)
                    .unwrap_or(Value::Null)
            };
            Ok(JVal::Owned(out))
        }
        "to_array" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &[])?;
            if v.array_elems_ref().is_some() {
                Ok(v.clone())
            } else {
                Ok(JVal::Array(vec![v.clone()]))
            }
        }
        "to_string" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &[])?;
            if v.is_string() {
                Ok(v.clone())
            } else {
                Ok(JVal::Owned(Value::String(v.to_value_cloned().to_string())))
            }
        }
        "to_number" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &[])?;
            if v.is_number() {
                return Ok(v.clone());
            }
            if let Some(s) = v.as_str() {
                let trimmed = s.trim();
                if let Ok(i) = trimmed.parse::<i64>() {
                    return Ok(JVal::Owned(Value::Number(Number::from(i))));
                }
                if is_json_integer_str(trimmed) {
                    if let Ok(num) = trimmed.parse::<Number>() {
                        return Ok(JVal::Owned(Value::Number(num)));
                    }
                }
                if let Ok(f) = trimmed.parse::<f64>() {
                    if f.is_finite() {
                        return Ok(JVal::Owned(
                            Number::from_f64(f)
                                .map(Value::Number)
                                .unwrap_or(Value::Null),
                        ));
                    }
                }
            }
            Ok(JVal::null())
        }
        "type" => {
            check_arity(name, 1, resolved.len())?;
            let v = resolved[0].as_val(name, &[])?;
            Ok(JVal::Owned(Value::String(v.jmespath_type().to_string())))
        }
        _ => Err(JmesPathError::UnknownFunction {
            name: name.to_string(),
        }),
    }
}

fn f64_to_int_json(f: f64) -> Value {
    if f.is_finite() && f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
        Value::Number(Number::from(f as i64))
    } else {
        Number::from_f64(f)
            .map(Value::Number)
            .unwrap_or(Value::Null)
    }
}

fn eval_json_min_max<'a, 'de>(
    name: &str,
    resolved: &[JsonArg<'a, 'de>],
    is_max: bool,
) -> Result<JVal<'a, 'de>, JmesPathError> {
    check_arity(name, 1, resolved.len())?;
    let v = resolved[0].as_val(name, &["array-number", "array-string"])?;
    let Some(arr) = v.array_elems_ref() else {
        return Err(type_err(name, v, &["array-number", "array-string"]));
    };
    if arr.is_empty() {
        return Ok(JVal::null());
    }
    let expect_num = if arr[0].is_number() {
        true
    } else if arr[0].is_string() {
        false
    } else {
        return Err(type_err(name, &arr[0], &["array-number", "array-string"]));
    };
    let mut best_idx = 0usize;
    for (idx, item) in arr.iter().enumerate().skip(1) {
        let ok = if expect_num {
            item.is_number()
        } else {
            item.is_string()
        };
        if !ok {
            return Err(type_err(name, item, &["array-number", "array-string"]));
        }
        if let Some(ord) = jval_ord(item, &arr[best_idx]) {
            if (is_max && ord == Ordering::Greater) || (!is_max && ord == Ordering::Less) {
                best_idx = idx;
            }
        }
    }
    Ok(arr.into_iter().nth(best_idx).unwrap())
}

fn eval_json_min_max_by<'a, 'de>(
    name: &str,
    resolved: &[JsonArg<'a, 'de>],
    is_max: bool,
) -> Result<JVal<'a, 'de>, JmesPathError> {
    check_arity(name, 2, resolved.len())?;
    let arr_val = resolved[0].as_val(name, &["array"])?;
    let Some(arr) = arr_val.array_elems_ref() else {
        return Err(type_err(name, arr_val, &["array"]));
    };
    let expref = resolved[1].as_expref(name)?;
    if arr.is_empty() {
        return Ok(JVal::null());
    }
    let first_key = eval_jval(expref, &arr[0])?;
    let expect_num = if first_key.is_number() {
        true
    } else if first_key.is_string() {
        false
    } else {
        return Err(type_err(name, &first_key, &["number", "string"]));
    };
    let expected_slice = if expect_num {
        &["number"][..]
    } else {
        &["string"][..]
    };
    let mut best_key = first_key;
    let mut best_idx = 0usize;
    for (idx, elem) in arr.iter().enumerate().skip(1) {
        let key = eval_jval(expref, elem)?;
        let ok = if expect_num {
            key.is_number()
        } else {
            key.is_string()
        };
        if !ok {
            return Err(type_err(name, &key, expected_slice));
        }
        if let Some(ord) = jval_ord(&key, &best_key) {
            if (is_max && ord == Ordering::Greater) || (!is_max && ord == Ordering::Less) {
                best_key = key;
                best_idx = idx;
            }
        }
    }
    Ok(arr.into_iter().nth(best_idx).unwrap())
}
