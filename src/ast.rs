use serde_json::Value;

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBool, PyDict, PyInt, PyList};

/// Returns `true` if `s` is a valid JSON integer lexeme (optional leading `-` followed by ASCII
/// digits, with no decimal point or exponent).
pub(crate) fn is_json_integer_str(s: &str) -> bool {
    let digits = s.strip_prefix('-').unwrap_or(s);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Comparison operators supported by JMESPath comparator expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Comparator {
    Eq,
    Ne,
    Lt,
    Lte,
    Gt,
    Gte,
}

impl Comparator {
    pub fn as_str(self) -> &'static str {
        match self {
            Comparator::Eq => "eq",
            Comparator::Ne => "ne",
            Comparator::Lt => "lt",
            Comparator::Lte => "lte",
            Comparator::Gt => "gt",
            Comparator::Gte => "gte",
        }
    }
}

/// Pure-Rust JMESPath Abstract Syntax Tree.
#[derive(Debug, Clone, PartialEq)]
pub enum Ast {
    Field(String),
    Subexpression(Vec<Ast>),
    Index(i64),
    IndexExpression(Vec<Ast>),
    Slice {
        start: Option<i64>,
        stop: Option<i64>,
        step: Option<i64>,
    },
    Projection {
        left: Box<Ast>,
        right: Box<Ast>,
    },
    ValueProjection {
        left: Box<Ast>,
        right: Box<Ast>,
    },
    FilterProjection {
        left: Box<Ast>,
        right: Box<Ast>,
        condition: Box<Ast>,
    },
    Flatten(Box<Ast>),
    Identity,
    Current,
    Literal(Value),
    MultiSelectList(Vec<Ast>),
    MultiSelectDict(Vec<(String, Ast)>),
    Or {
        left: Box<Ast>,
        right: Box<Ast>,
    },
    And {
        left: Box<Ast>,
        right: Box<Ast>,
    },
    Not(Box<Ast>),
    Pipe {
        left: Box<Ast>,
        right: Box<Ast>,
    },
    Comparator {
        op: Comparator,
        left: Box<Ast>,
        right: Box<Ast>,
    },
    Function {
        name: String,
        args: Vec<Ast>,
    },
    Expref(Box<Ast>),
}

impl Ast {
    /// Render the AST in the exact Graphviz DOT format produced by upstream `GraphvizVisitor`.
    pub fn render_dot(&self) -> String {
        let mut lines = Vec::new();
        let mut count: usize = 1;
        lines.push("digraph AST {".to_string());
        let root_name = format!("{}{}", self.node_type(), count);
        count += 1;
        self.render_dot_node(&root_name, &mut lines, &mut count);
        lines.push("}".to_string());
        lines.join("\n")
    }

    pub fn node_type(&self) -> &'static str {
        match self {
            Ast::Field(_) => "field",
            Ast::Subexpression(_) => "subexpression",
            Ast::Index(_) => "index",
            Ast::IndexExpression(_) => "index_expression",
            Ast::Slice { .. } => "slice",
            Ast::Projection { .. } => "projection",
            Ast::ValueProjection { .. } => "value_projection",
            Ast::FilterProjection { .. } => "filter_projection",
            Ast::Flatten(_) => "flatten",
            Ast::Identity => "identity",
            Ast::Current => "current",
            Ast::Literal(_) => "literal",
            Ast::MultiSelectList(_) => "multi_select_list",
            Ast::MultiSelectDict(_) => "multi_select_dict",
            Ast::Or { .. } => "or_expression",
            Ast::And { .. } => "and_expression",
            Ast::Not(_) => "not_expression",
            Ast::Pipe { .. } => "pipe",
            Ast::Comparator { .. } => "comparator",
            Ast::Function { .. } => "function_expression",
            Ast::Expref(_) => "expref",
        }
    }

    fn render_dot_node(&self, current: &str, lines: &mut Vec<String>, count: &mut usize) {
        let value_str = match self {
            Ast::Field(name) => name.clone(),
            Ast::Index(idx) => idx.to_string(),
            Ast::Literal(v) => v.to_string(),
            Ast::Comparator { op, .. } => op.as_str().to_string(),
            Ast::Function { name, .. } => name.clone(),
            _ => String::new(),
        };
        lines.push(format!(
            "{current} [label=\"{}({value_str})\"]",
            self.node_type()
        ));

        match self {
            Ast::Subexpression(children)
            | Ast::IndexExpression(children)
            | Ast::MultiSelectList(children)
            | Ast::Function { args: children, .. } => {
                for child in children {
                    let child_name = format!("{}{}", child.node_type(), *count);
                    *count += 1;
                    lines.push(format!("  {current} -> {child_name}"));
                    child.render_dot_node(&child_name, lines, count);
                }
            }
            Ast::MultiSelectDict(pairs) => {
                for (key, node) in pairs {
                    let kv_name = format!("key_val_pair{}", *count);
                    *count += 1;
                    lines.push(format!("  {current} -> {kv_name}"));
                    lines.push(format!("{kv_name} [label=\"key_val_pair({key})\"]"));
                    let child_name = format!("{}{}", node.node_type(), *count);
                    *count += 1;
                    lines.push(format!("  {kv_name} -> {child_name}"));
                    node.render_dot_node(&child_name, lines, count);
                }
            }
            Ast::Projection { left, right }
            | Ast::ValueProjection { left, right }
            | Ast::Or { left, right }
            | Ast::And { left, right }
            | Ast::Pipe { left, right }
            | Ast::Comparator { left, right, .. } => {
                for child in [left.as_ref(), right.as_ref()] {
                    let child_name = format!("{}{}", child.node_type(), *count);
                    *count += 1;
                    lines.push(format!("  {current} -> {child_name}"));
                    child.render_dot_node(&child_name, lines, count);
                }
            }
            Ast::FilterProjection {
                left,
                right,
                condition,
            } => {
                for child in [left.as_ref(), right.as_ref(), condition.as_ref()] {
                    let child_name = format!("{}{}", child.node_type(), *count);
                    *count += 1;
                    lines.push(format!("  {current} -> {child_name}"));
                    child.render_dot_node(&child_name, lines, count);
                }
            }
            Ast::Flatten(inner) | Ast::Not(inner) | Ast::Expref(inner) => {
                let child_name = format!("{}{}", inner.node_type(), *count);
                *count += 1;
                lines.push(format!("  {current} -> {child_name}"));
                inner.render_dot_node(&child_name, lines, count);
            }
            Ast::Field(_)
            | Ast::Index(_)
            | Ast::Slice { .. }
            | Ast::Identity
            | Ast::Current
            | Ast::Literal(_) => {}
        }
    }

    /// Convert this Rust AST into the exact Python dict structure used by `jmespath.ast`.
    #[cfg(feature = "python")]
    pub fn to_py_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("type", self.node_type())?;
        match self {
            Ast::Field(name) => {
                d.set_item("children", PyList::empty(py))?;
                d.set_item("value", name)?;
            }
            Ast::Subexpression(children)
            | Ast::IndexExpression(children)
            | Ast::MultiSelectList(children) => {
                let list = PyList::empty(py);
                for child in children {
                    list.append(child.to_py_dict(py)?)?;
                }
                d.set_item("children", list)?;
            }
            Ast::Index(idx) => {
                d.set_item("value", *idx)?;
                d.set_item("children", PyList::empty(py))?;
            }
            Ast::Slice { start, stop, step } => {
                let list = PyList::empty(py);
                list.append(*start)?;
                list.append(*stop)?;
                list.append(*step)?;
                d.set_item("children", list)?;
            }
            Ast::Projection { left, right }
            | Ast::ValueProjection { left, right }
            | Ast::Or { left, right }
            | Ast::And { left, right }
            | Ast::Pipe { left, right } => {
                let list = PyList::empty(py);
                list.append(left.to_py_dict(py)?)?;
                list.append(right.to_py_dict(py)?)?;
                d.set_item("children", list)?;
            }
            Ast::FilterProjection {
                left,
                right,
                condition,
            } => {
                let list = PyList::empty(py);
                list.append(left.to_py_dict(py)?)?;
                list.append(right.to_py_dict(py)?)?;
                list.append(condition.to_py_dict(py)?)?;
                d.set_item("children", list)?;
            }
            Ast::Flatten(inner) | Ast::Not(inner) | Ast::Expref(inner) => {
                let list = PyList::empty(py);
                list.append(inner.to_py_dict(py)?)?;
                d.set_item("children", list)?;
            }
            Ast::Identity | Ast::Current => {
                d.set_item("children", PyList::empty(py))?;
            }
            Ast::Literal(val) => {
                d.set_item("value", json_value_to_py(py, val)?)?;
                d.set_item("children", PyList::empty(py))?;
            }
            Ast::MultiSelectDict(pairs) => {
                let list = PyList::empty(py);
                for (key, node) in pairs {
                    let kv = PyDict::new(py);
                    kv.set_item("type", "key_val_pair")?;
                    let kv_children = PyList::empty(py);
                    kv_children.append(node.to_py_dict(py)?)?;
                    kv.set_item("children", kv_children)?;
                    kv.set_item("value", key)?;
                    list.append(kv)?;
                }
                d.set_item("children", list)?;
            }
            Ast::Comparator { op, left, right } => {
                let list = PyList::empty(py);
                list.append(left.to_py_dict(py)?)?;
                list.append(right.to_py_dict(py)?)?;
                d.set_item("children", list)?;
                d.set_item("value", op.as_str())?;
            }
            Ast::Function { name, args } => {
                let list = PyList::empty(py);
                for arg in args {
                    list.append(arg.to_py_dict(py)?)?;
                }
                d.set_item("children", list)?;
                d.set_item("value", name)?;
            }
        }
        Ok(d)
    }
}

/// Convert a `serde_json::Value` into a Python object (preserving key insertion order).
#[cfg(feature = "python")]
pub fn json_value_to_py<'py>(py: Python<'py>, val: &Value) -> PyResult<Bound<'py, PyAny>> {
    match val {
        Value::Null => Ok(py.None().into_bound(py)),
        Value::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any())
            } else if is_json_integer_str(n.as_str()) {
                py.get_type::<PyInt>().call1((n.as_str(),))
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any())
            } else {
                Ok(py.None().into_bound(py))
            }
        }
        Value::String(s) => Ok(s.into_pyobject(py)?.into_any()),
        Value::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                list.append(json_value_to_py(py, item)?)?;
            }
            Ok(list.into_any())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_value_to_py(py, v)?)?;
            }
            Ok(dict.into_any())
        }
    }
}

/// Convert a `serde_json::Value` into a Python object using a custom `dict_cls` when provided.
#[cfg(feature = "python")]
pub fn json_value_to_py_with_dict_cls<'py>(
    py: Python<'py>,
    val: &Value,
    dict_cls: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(cls) = dict_cls else {
        return json_value_to_py(py, val);
    };
    match val {
        Value::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                list.append(json_value_to_py_with_dict_cls(py, item, Some(cls))?)?;
            }
            Ok(list.into_any())
        }
        Value::Object(map) => {
            let obj = cls.call0()?;
            for (k, v) in map {
                let py_v = json_value_to_py_with_dict_cls(py, v, Some(cls))?;
                obj.set_item(k, py_v)?;
            }
            Ok(obj)
        }
        _ => json_value_to_py(py, val),
    }
}
