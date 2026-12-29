use std::cell::RefCell;
use std::cmp::Ordering;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PySequence, PyString, PyTuple,
};

use crate::ast::{json_value_to_py, Ast, Comparator};
use crate::error::JmesPathError;
use crate::functions::eval_py_function;
use crate::json_eval::slice_indices;

type StrCacheEntry<'py> = ((usize, usize), Bound<'py, PyString>);

/// Evaluation options matching `jmespath.Options(dict_cls=..., custom_functions=...)`.
pub struct EvalOptions<'py> {
    pub dict_cls: Option<Bound<'py, PyAny>>,
    pub custom_functions: Option<Bound<'py, PyAny>>,
    /// Per-call cache of interned Python strings keyed by AST `&str` address+len,
    /// avoiding repeated `PyString` allocation & hashing inside projection/filter loops.
    str_cache: RefCell<Vec<StrCacheEntry<'py>>>,
}

impl<'py> EvalOptions<'py> {
    pub fn empty() -> Self {
        Self {
            dict_cls: None,
            custom_functions: None,
            str_cache: RefCell::new(Vec::new()),
        }
    }

    pub fn intern_ast_str(&self, py: Python<'py>, s: &str) -> Bound<'py, PyString> {
        let key = (s.as_ptr() as usize, s.len());
        {
            let cache = self.str_cache.borrow();
            for (k, v) in cache.iter() {
                if *k == key {
                    return v.clone();
                }
            }
        }
        let interned = PyString::intern(py, s).to_owned();
        let mut cache = self.str_cache.borrow_mut();
        if cache.len() < 64 {
            cache.push((key, interned.clone()));
        }
        interned
    }

    pub fn from_py_options(options: Option<&Bound<'py, PyAny>>) -> PyResult<Self> {
        let Some(opt) = options else {
            return Ok(Self::empty());
        };
        if opt.is_none() {
            return Ok(Self::empty());
        }
        let dict_cls_raw = opt.getattr("dict_cls")?;
        let dict_cls = if dict_cls_raw.is_none() {
            None
        } else {
            Some(dict_cls_raw)
        };
        let custom_fn_raw = opt.getattr("custom_functions")?;
        let custom_functions = if custom_fn_raw.is_none() {
            None
        } else {
            Some(custom_fn_raw)
        };
        Ok(Self {
            dict_cls,
            custom_functions,
            str_cache: RefCell::new(Vec::new()),
        })
    }
}

/// Wrapper for an expression reference (`&expr`) passed to Python `custom_functions`.
#[pyclass(name = "_Expression", frozen)]
pub struct PyRustExpression {
    ast: Arc<Ast>,
    dict_cls: Option<Py<PyAny>>,
    custom_functions: Option<Py<PyAny>>,
}

#[pymethods]
impl PyRustExpression {
    #[getter]
    fn expression<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.ast.to_py_dict(py)
    }

    #[pyo3(signature = (_node, value))]
    fn visit<'py>(
        &self,
        py: Python<'py>,
        _node: &Bound<'py, PyAny>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let opts = EvalOptions {
            dict_cls: self.dict_cls.as_ref().map(|o| o.bind(py).clone()),
            custom_functions: self.custom_functions.as_ref().map(|o| o.bind(py).clone()),
            str_cache: RefCell::new(Vec::new()),
        };
        eval_py(py, &self.ast, value, &opts)
    }
}

pub fn make_py_expref<'py>(
    py: Python<'py>,
    ast: &Ast,
    opts: &EvalOptions<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let expr_obj = PyRustExpression {
        ast: Arc::new(ast.clone()),
        dict_cls: opts.dict_cls.as_ref().map(|o| o.clone().unbind()),
        custom_functions: opts.custom_functions.as_ref().map(|o| o.clone().unbind()),
    };
    Ok(Py::new(py, expr_obj)?.into_bound(py).into_any())
}

/// Evaluate a parsed JMESPath AST directly against a Python object (`&Bound<'py, PyAny>`).
///
/// Zero JSON serialization and zero cyclic Python object references.
pub fn eval_py<'py>(
    py: Python<'py>,
    ast: &Ast,
    value: &Bound<'py, PyAny>,
    opts: &EvalOptions<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    match ast {
        Ast::Field(name) => eval_field(py, name, value, opts),
        Ast::Subexpression(children) => {
            let mut cur = value.clone();
            for child in children {
                cur = eval_py(py, child, &cur, opts)?;
            }
            Ok(cur)
        }
        Ast::Index(idx) => eval_index(py, *idx, value),
        Ast::IndexExpression(children) => {
            let mut cur = value.clone();
            for child in children {
                cur = eval_py(py, child, &cur, opts)?;
            }
            Ok(cur)
        }
        Ast::Slice { start, stop, step } => eval_slice(py, *start, *stop, *step, value),
        Ast::Projection { left, right } => {
            let base = eval_py(py, left, value, opts)?;
            let is_ident = matches!(right.as_ref(), Ast::Identity);
            if let Ok(list) = base.cast::<PyList>() {
                let collected = PyList::empty(py);
                for elem in list.iter() {
                    if is_ident {
                        if !elem.is_none() {
                            collected.append(elem)?;
                        }
                    } else {
                        let current = eval_py(py, right, &elem, opts)?;
                        if !current.is_none() {
                            collected.append(current)?;
                        }
                    }
                }
                return Ok(collected.into_any());
            }
            if let Ok(tuple) = base.cast::<PyTuple>() {
                let collected = PyList::empty(py);
                for elem in tuple.iter() {
                    let current = if is_ident {
                        elem
                    } else {
                        eval_py(py, right, &elem, opts)?
                    };
                    if !current.is_none() {
                        collected.append(current)?;
                    }
                }
                return Ok(collected.into_any());
            }
            if is_custom_sequence(py, &base)? {
                let collected = PyList::empty(py);
                for elem_res in base.try_iter()? {
                    let elem = elem_res?;
                    let current = if is_ident {
                        elem
                    } else {
                        eval_py(py, right, &elem, opts)?
                    };
                    if !current.is_none() {
                        collected.append(current)?;
                    }
                }
                return Ok(collected.into_any());
            }
            Ok(py.None().into_bound(py))
        }
        Ast::ValueProjection { left, right } => {
            let base = eval_py(py, left, value, opts)?;
            if let Ok(dict) = base.cast::<PyDict>() {
                let collected = PyList::empty(py);
                for (_k, elem) in dict.iter() {
                    let current = eval_py(py, right, &elem, opts)?;
                    if !current.is_none() {
                        collected.append(current)?;
                    }
                }
                return Ok(collected.into_any());
            }
            if is_known_non_mapping(&base) {
                return Ok(py.None().into_bound(py));
            }
            let Ok(values_method) = base.getattr("values") else {
                return Ok(py.None().into_bound(py));
            };
            let values_obj = values_method.call0()?;
            let collected = PyList::empty(py);
            for elem_res in values_obj.try_iter()? {
                let elem = elem_res?;
                let current = eval_py(py, right, &elem, opts)?;
                if !current.is_none() {
                    collected.append(current)?;
                }
            }
            Ok(collected.into_any())
        }
        Ast::FilterProjection {
            left,
            right,
            condition,
        } => {
            let base = eval_py(py, left, value, opts)?;
            let is_ident = matches!(right.as_ref(), Ast::Identity);
            if let Ok(list) = base.cast::<PyList>() {
                let collected = PyList::empty(py);
                for elem in list.iter() {
                    let cond = eval_py(py, condition, &elem, opts)?;
                    if !py_is_false(py, &cond)? {
                        if is_ident {
                            if !elem.is_none() {
                                collected.append(elem)?;
                            }
                        } else {
                            let current = eval_py(py, right, &elem, opts)?;
                            if !current.is_none() {
                                collected.append(current)?;
                            }
                        }
                    }
                }
                return Ok(collected.into_any());
            }
            let Some(items) = extract_array_items(py, &base)? else {
                return Ok(py.None().into_bound(py));
            };
            let collected = PyList::empty(py);
            for elem in items {
                let cond = eval_py(py, condition, &elem, opts)?;
                if !py_is_false(py, &cond)? {
                    let current = if is_ident {
                        elem
                    } else {
                        eval_py(py, right, &elem, opts)?
                    };
                    if !current.is_none() {
                        collected.append(current)?;
                    }
                }
            }
            Ok(collected.into_any())
        }
        Ast::Flatten(inner) => {
            let base = eval_py(py, inner, value, opts)?;
            if let Ok(list) = base.cast::<PyList>() {
                let merged = PyList::empty(py);
                for elem in list.iter() {
                    if let Ok(sub_list) = elem.cast::<PyList>() {
                        for sub in sub_list.iter() {
                            merged.append(sub)?;
                        }
                    } else if let Some(sub_items) = extract_array_items(py, &elem)? {
                        for sub in sub_items {
                            merged.append(sub)?;
                        }
                    } else {
                        merged.append(elem)?;
                    }
                }
                return Ok(merged.into_any());
            }
            let Some(items) = extract_array_items(py, &base)? else {
                return Ok(py.None().into_bound(py));
            };
            let merged = PyList::empty(py);
            for elem in items {
                if let Some(sub_items) = extract_array_items(py, &elem)? {
                    for sub in sub_items {
                        merged.append(sub)?;
                    }
                } else {
                    merged.append(elem)?;
                }
            }
            Ok(merged.into_any())
        }
        Ast::Identity | Ast::Current => Ok(value.clone()),
        Ast::Literal(lit) => match lit {
            serde_json::Value::String(s) => Ok(opts.intern_ast_str(py, s).into_any()),
            other => json_value_to_py(py, other),
        },
        Ast::MultiSelectList(children) => {
            if value.is_none() {
                return Ok(py.None().into_bound(py));
            }
            let collected = PyList::empty(py);
            for child in children {
                collected.append(eval_py(py, child, value, opts)?)?;
            }
            Ok(collected.into_any())
        }
        Ast::MultiSelectDict(pairs) => {
            if value.is_none() {
                return Ok(py.None().into_bound(py));
            }
            if let Some(cls) = &opts.dict_cls {
                let collected = cls.call0()?;
                for (key, node) in pairs {
                    let v = eval_py(py, node, value, opts)?;
                    let py_key = opts.intern_ast_str(py, key);
                    collected.set_item(py_key, v)?;
                }
                Ok(collected)
            } else {
                let collected = PyDict::new(py);
                for (key, node) in pairs {
                    let v = eval_py(py, node, value, opts)?;
                    let py_key = opts.intern_ast_str(py, key);
                    collected.set_item(py_key, v)?;
                }
                Ok(collected.into_any())
            }
        }
        Ast::Or { left, right } => {
            let matched = eval_py(py, left, value, opts)?;
            if py_is_false(py, &matched)? {
                eval_py(py, right, value, opts)
            } else {
                Ok(matched)
            }
        }
        Ast::And { left, right } => {
            let matched = eval_py(py, left, value, opts)?;
            if py_is_false(py, &matched)? {
                Ok(matched)
            } else {
                eval_py(py, right, value, opts)
            }
        }
        Ast::Not(inner) => {
            let original = eval_py(py, inner, value, opts)?;
            let result = if py_is_actual_number(py, &original)? {
                // In JMESPath, 0 (and 0.0) are truthy, so !0 is False.
                false
            } else {
                !original.is_truthy()?
            };
            Ok(PyBool::new(py, result).to_owned().into_any())
        }
        Ast::Pipe { left, right } => {
            let lhs = eval_py(py, left, value, opts)?;
            eval_py(py, right, &lhs, opts)
        }
        Ast::Comparator { op, left, right } => {
            let lhs = eval_py(py, left, value, opts)?;
            let rhs = eval_py(py, right, value, opts)?;
            match op {
                Comparator::Eq => {
                    let eq = py_jmespath_eq(py, &lhs, &rhs)?;
                    Ok(PyBool::new(py, eq).to_owned().into_any())
                }
                Comparator::Ne => {
                    let eq = py_jmespath_eq(py, &lhs, &rhs)?;
                    Ok(PyBool::new(py, !eq).to_owned().into_any())
                }
                Comparator::Lt | Comparator::Lte | Comparator::Gt | Comparator::Gte => {
                    match py_jmespath_ord(py, &lhs, &rhs)? {
                        Some(ord) => {
                            let res = match op {
                                Comparator::Lt => ord == Ordering::Less,
                                Comparator::Lte => ord != Ordering::Greater,
                                Comparator::Gt => ord == Ordering::Greater,
                                Comparator::Gte => ord != Ordering::Less,
                                _ => unreachable!(),
                            };
                            Ok(PyBool::new(py, res).to_owned().into_any())
                        }
                        None => Ok(py.None().into_bound(py)),
                    }
                }
            }
        }
        Ast::Function { name, args } => eval_py_function(py, name, args, value, opts),
        Ast::Expref(inner) => make_py_expref(py, inner, opts),
    }
}

fn is_known_non_mapping(val: &Bound<'_, PyAny>) -> bool {
    val.is_none()
        || val.is_instance_of::<PyList>()
        || val.is_instance_of::<PyTuple>()
        || val.is_instance_of::<PyString>()
        || val.is_instance_of::<PyInt>()
        || val.is_instance_of::<PyFloat>()
        || val.is_instance_of::<PyBytes>()
        || val.is_instance_of::<PyByteArray>()
}

fn eval_field<'py>(
    py: Python<'py>,
    name: &str,
    value: &Bound<'py, PyAny>,
    opts: &EvalOptions<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(dict) = value.cast::<PyDict>() {
        let key = opts.intern_ast_str(py, name);
        return match dict.get_item(&key)? {
            Some(v) => Ok(v),
            None => Ok(py.None().into_bound(py)),
        };
    }
    if is_known_non_mapping(value) {
        return Ok(py.None().into_bound(py));
    }
    let key = opts.intern_ast_str(py, name);
    match value.getattr("get") {
        Ok(get_method) => get_method.call1((key,)),
        Err(_) => Ok(py.None().into_bound(py)),
    }
}

fn eval_index<'py>(
    py: Python<'py>,
    idx: i64,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(list) = value.cast::<PyList>() {
        let len = list.len() as i128;
        let mut pos = idx as i128;
        if pos < 0 {
            pos += len;
        }
        if pos < 0 || pos >= len {
            return Ok(py.None().into_bound(py));
        }
        return list.get_item(pos as usize);
    }
    if let Ok(tuple) = value.cast::<PyTuple>() {
        let len = tuple.len() as i128;
        let mut pos = idx as i128;
        if pos < 0 {
            pos += len;
        }
        if pos < 0 || pos >= len {
            return Ok(py.None().into_bound(py));
        }
        return tuple.get_item(pos as usize);
    }
    if is_custom_sequence(py, value)? {
        let seq = value.cast::<PySequence>()?;
        let len = seq.len()? as i128;
        let mut pos = idx as i128;
        if pos < 0 {
            pos += len;
        }
        if pos < 0 || pos >= len {
            return Ok(py.None().into_bound(py));
        }
        return seq.get_item(pos as usize);
    }
    Ok(py.None().into_bound(py))
}

fn eval_slice<'py>(
    py: Python<'py>,
    start: Option<i64>,
    stop: Option<i64>,
    step: Option<i64>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let step_val = step.unwrap_or(1);
    if step_val == 0 {
        return Err(JmesPathError::InvalidValue {
            message: "slice step cannot be zero".to_string(),
        }
        .into_py_err(py));
    }
    if let Ok(list) = value.cast::<PyList>() {
        let indices = slice_indices(list.len(), start, stop, step_val);
        let out = PyList::empty(py);
        for idx in indices {
            out.append(list.get_item(idx)?)?;
        }
        return Ok(out.into_any());
    }
    if let Ok(tuple) = value.cast::<PyTuple>() {
        let indices = slice_indices(tuple.len(), start, stop, step_val);
        let out = PyList::empty(py);
        for idx in indices {
            out.append(tuple.get_item(idx)?)?;
        }
        return Ok(out.into_any());
    }
    if is_custom_sequence(py, value)? {
        let seq = value.cast::<PySequence>()?;
        let len = seq.len()?;
        let indices = slice_indices(len, start, stop, step_val);
        let out = PyList::empty(py);
        for idx in indices {
            out.append(seq.get_item(idx)?)?;
        }
        return Ok(out.into_any());
    }
    Ok(py.None().into_bound(py))
}

/// Returns true if `value` is a non-string, non-bytes custom `collections.abc.Sequence`
/// (excluding fast-path `PyList` and `PyTuple` which are handled earlier).
pub fn is_custom_sequence(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_none()
        || value.is_instance_of::<PyDict>()
        || value.is_instance_of::<PyString>()
        || value.is_instance_of::<PyInt>()
        || value.is_instance_of::<PyFloat>()
        || value.is_instance_of::<PyBytes>()
        || value.is_instance_of::<PyByteArray>()
        || value.is_instance_of::<PyList>()
        || value.is_instance_of::<PyTuple>()
    {
        return Ok(false);
    }
    let abc = py.import("collections.abc")?;
    let seq_cls = abc.getattr("Sequence")?;
    value.is_instance(&seq_cls)
}

/// Returns true if `value` is a custom `collections.abc.Mapping` (not a `PyDict`).
pub fn is_custom_mapping(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_none() || value.is_instance_of::<PyDict>() || is_known_non_mapping(value) {
        return Ok(false);
    }
    let abc = py.import("collections.abc")?;
    let map_cls = abc.getattr("Mapping")?;
    value.is_instance(&map_cls)
}

/// Extract elements if `value` is a `PyList`, `PyTuple`, or custom `Sequence` (excluding str/bytes).
pub fn extract_array_items<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    if let Ok(list) = value.cast::<PyList>() {
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            out.push(item);
        }
        return Ok(Some(out));
    }
    if let Ok(tuple) = value.cast::<PyTuple>() {
        let mut out = Vec::with_capacity(tuple.len());
        for item in tuple.iter() {
            out.push(item);
        }
        return Ok(Some(out));
    }
    if is_custom_sequence(py, value)? {
        let mut out = Vec::new();
        for item in value.try_iter()? {
            out.push(item?);
        }
        return Ok(Some(out));
    }
    Ok(None)
}

/// JMESPath truthiness: `None`, `False`, `""`, `[]`, `{}` (and empty sequences/mappings) are false;
/// all numbers including `0` and `0.0` are true.
pub fn py_is_false(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_none() {
        return Ok(true);
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(!value.is_truthy()?);
    }
    if value.is_instance_of::<PyInt>() || value.is_instance_of::<PyFloat>() {
        return Ok(false);
    }
    if let Ok(s) = value.cast::<PyString>() {
        return s.is_empty();
    }
    if let Ok(l) = value.cast::<PyList>() {
        return Ok(l.is_empty());
    }
    if let Ok(d) = value.cast::<PyDict>() {
        return Ok(d.is_empty());
    }
    if let Ok(t) = value.cast::<PyTuple>() {
        return Ok(t.is_empty());
    }
    if py_is_actual_number(py, value)? {
        return Ok(false);
    }
    if is_custom_sequence(py, value)? || is_custom_mapping(py, value)? {
        return Ok(value.len()? == 0);
    }
    Ok(false)
}

/// Returns true iff `value` is a numeric type (`int`, `float`, `numbers.Number`) and NOT `bool`.
pub fn py_is_actual_number(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_instance_of::<PyBool>() {
        return Ok(false);
    }
    if value.is_instance_of::<PyInt>() || value.is_instance_of::<PyFloat>() {
        return Ok(true);
    }
    if value.is_none()
        || value.is_instance_of::<PyString>()
        || value.is_instance_of::<PyList>()
        || value.is_instance_of::<PyDict>()
        || value.is_instance_of::<PyTuple>()
    {
        return Ok(false);
    }
    let numbers = py.import("numbers")?;
    let number_cls = numbers.getattr("Number")?;
    value.is_instance(&number_cls)
}

/// Recursive JMESPath equality where `bool` never equals `int`/`float` (`0 != False`, `1 != True`).
pub fn py_jmespath_eq(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    // Fast None check
    if a.is_none() || b.is_none() {
        return Ok(a.is_none() && b.is_none());
    }
    // Fast Bool check (must precede Int because bool subclasses int in Python)
    let a_bool = a.is_instance_of::<PyBool>();
    let b_bool = b.is_instance_of::<PyBool>();
    if a_bool || b_bool {
        return if a_bool && b_bool {
            Ok(a.is_truthy()? == b.is_truthy()?)
        } else {
            Ok(false)
        };
    }
    // Fast String check (pointer-equality fast path for interned strings)
    if let (Ok(sa), Ok(sb)) = (a.cast::<PyString>(), b.cast::<PyString>()) {
        if sa.is(sb) {
            return Ok(true);
        }
        return Ok(sa.to_cow()? == sb.to_cow()?);
    }
    if a.is_instance_of::<PyString>() || b.is_instance_of::<PyString>() {
        return Ok(false);
    }
    // Fast Int/Float checks
    if a.is_instance_of::<PyInt>() && b.is_instance_of::<PyInt>() {
        if let (Ok(ia), Ok(ib)) = (a.extract::<i64>(), b.extract::<i64>()) {
            return Ok(ia == ib);
        }
        return a.eq(b);
    }
    if let (Ok(fa), Ok(fb)) = (a.cast::<PyFloat>(), b.cast::<PyFloat>()) {
        return Ok(fa.value() == fb.value());
    }
    if (a.is_instance_of::<PyInt>() || a.is_instance_of::<PyFloat>())
        && (b.is_instance_of::<PyInt>() || b.is_instance_of::<PyFloat>())
    {
        return a.eq(b);
    }
    // Recursive List / Tuple check
    if let (Some(la), Some(lb)) = (extract_array_items(py, a)?, extract_array_items(py, b)?) {
        if la.len() != lb.len() {
            return Ok(false);
        }
        for (ea, eb) in la.iter().zip(lb.iter()) {
            if !py_jmespath_eq(py, ea, eb)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    // Recursive Dict check
    if let (Ok(da), Ok(db)) = (a.cast::<PyDict>(), b.cast::<PyDict>()) {
        if da.len() != db.len() {
            return Ok(false);
        }
        for (k, va) in da.iter() {
            match db.get_item(&k)? {
                Some(vb) => {
                    if !py_jmespath_eq(py, &va, &vb)? {
                        return Ok(false);
                    }
                }
                None => return Ok(false),
            }
        }
        return Ok(true);
    }
    // Generic fallback (e.g. Decimal vs int, Mapping vs dict)
    a.eq(b)
}

/// JMESPath ordering comparator for `<, <=, >, >=`.
/// Supports number-vs-number (including Decimal and arbitrary-precision int) and string-vs-string.
/// Returns `Ok(None)` when operands are not comparable (yielding `None` in JMESPath).
pub fn py_jmespath_ord(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<Option<Ordering>> {
    // String-vs-string fast path
    if let (Ok(sa), Ok(sb)) = (a.cast::<PyString>(), b.cast::<PyString>()) {
        return Ok(Some(sa.to_cow()?.cmp(&sb.to_cow()?)));
    }
    // Fast number-vs-number paths
    if !a.is_instance_of::<PyBool>() && !b.is_instance_of::<PyBool>() {
        if a.is_instance_of::<PyInt>() && b.is_instance_of::<PyInt>() {
            if let (Ok(ia), Ok(ib)) = (a.extract::<i64>(), b.extract::<i64>()) {
                return Ok(Some(ia.cmp(&ib)));
            }
        } else if let (Ok(fa), Ok(fb)) = (a.cast::<PyFloat>(), b.cast::<PyFloat>()) {
            return Ok(fa.value().partial_cmp(&fb.value()));
        }
    }
    // General numeric check (handles int-vs-float, big ints, Decimal, Fraction)
    if py_is_actual_number(py, a)? && py_is_actual_number(py, b)? {
        if a.lt(b)? {
            return Ok(Some(Ordering::Less));
        }
        if a.gt(b)? {
            return Ok(Some(Ordering::Greater));
        }
        if a.eq(b)? {
            return Ok(Some(Ordering::Equal));
        }
        return Ok(None);
    }
    Ok(None)
}
