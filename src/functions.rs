use std::cmp::Ordering;

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString};

use crate::ast::Ast;
use crate::error::{py_type_error, JmesPathError};
use crate::eval::{
    eval_py, extract_array_items, is_custom_mapping, is_custom_sequence, make_py_expref,
    py_is_actual_number, py_jmespath_eq, py_jmespath_ord, EvalOptions, PyRustExpression,
};

enum PyArg<'a, 'py> {
    Val(Bound<'py, PyAny>),
    Expref(&'a Ast),
}

impl<'a, 'py> PyArg<'a, 'py> {
    fn as_val(
        &self,
        py: Python<'py>,
        fn_name: &str,
        expected: &[&str],
    ) -> PyResult<&Bound<'py, PyAny>> {
        match self {
            PyArg::Val(v) => Ok(v),
            PyArg::Expref(_) => {
                let placeholder = "<expref>".into_pyobject(py)?.into_any();
                Err(py_type_error(py, fn_name, &placeholder, "expref", expected))
            }
        }
    }

    fn as_expref(&self, py: Python<'py>, fn_name: &str) -> PyResult<&'a Ast> {
        match self {
            PyArg::Expref(ast) => Ok(ast),
            PyArg::Val(v) => {
                let actual = jmespath_type_name(py, v)?;
                Err(py_type_error(py, fn_name, v, actual, &["expref"]))
            }
        }
    }
}

/// Evaluate a JMESPath function call against Python objects.
/// Uses pure-Rust implementations for all 26 built-ins when `custom_functions` is `None`.
pub fn eval_py_function<'py>(
    py: Python<'py>,
    name: &str,
    args: &[Ast],
    value: &Bound<'py, PyAny>,
    opts: &EvalOptions<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    // If the user passed `Options(custom_functions=...)`, delegate to it so custom
    // functions and built-in overrides work identically to upstream `jmespath.py`.
    if let Some(custom_funcs) = &opts.custom_functions {
        let resolved = PyList::empty(py);
        for arg in args {
            match arg {
                Ast::Expref(inner) => {
                    resolved.append(make_py_expref(py, inner, opts)?)?;
                }
                other => {
                    resolved.append(eval_py(py, other, value, opts)?)?;
                }
            }
        }
        return custom_funcs.call_method1("call_function", (name, resolved));
    }

    let mut resolved = Vec::with_capacity(args.len());
    for arg in args {
        match arg {
            Ast::Expref(inner) => resolved.push(PyArg::Expref(inner)),
            other => resolved.push(PyArg::Val(eval_py(py, other, value, opts)?)),
        }
    }

    match name {
        "abs" => fn_abs(py, &resolved),
        "avg" => fn_avg(py, &resolved),
        "ceil" => fn_ceil_or_floor(py, name, &resolved, true),
        "floor" => fn_ceil_or_floor(py, name, &resolved, false),
        "contains" => fn_contains(py, &resolved),
        "ends_with" => fn_starts_or_ends_with(py, name, &resolved, false),
        "starts_with" => fn_starts_or_ends_with(py, name, &resolved, true),
        "join" => fn_join(py, &resolved),
        "keys" => fn_keys(py, &resolved),
        "values" => fn_values(py, &resolved),
        "length" => fn_length(py, &resolved),
        "map" => fn_map(py, &resolved, opts),
        "max" => fn_min_or_max(py, name, &resolved, true),
        "min" => fn_min_or_max(py, name, &resolved, false),
        "max_by" => fn_min_or_max_by(py, name, &resolved, opts, true),
        "min_by" => fn_min_or_max_by(py, name, &resolved, opts, false),
        "merge" => fn_merge(py, &resolved),
        "not_null" => fn_not_null(py, &resolved),
        "reverse" => fn_reverse(py, &resolved),
        "sort" => fn_sort(py, &resolved),
        "sort_by" => fn_sort_by(py, &resolved, opts),
        "sum" => fn_sum(py, &resolved),
        "to_array" => fn_to_array(py, &resolved),
        "to_string" => fn_to_string(py, &resolved),
        "to_number" => fn_to_number(py, &resolved),
        "type" => fn_type(py, &resolved),
        _ => Err(JmesPathError::UnknownFunction {
            name: name.to_string(),
        }
        .into_py_err(py)),
    }
}

fn check_arity(py: Python<'_>, name: &str, expected: usize, actual: usize) -> PyResult<()> {
    if actual != expected {
        return Err(JmesPathError::Arity {
            expected,
            actual,
            function_name: name.to_string(),
        }
        .into_py_err(py));
    }
    Ok(())
}

fn check_variadic_arity(py: Python<'_>, name: &str, min: usize, actual: usize) -> PyResult<()> {
    if actual < min {
        return Err(JmesPathError::VariadicArity {
            expected: min,
            actual,
            function_name: name.to_string(),
        }
        .into_py_err(py));
    }
    Ok(())
}

pub fn jmespath_type_name(py: Python<'_>, val: &Bound<'_, PyAny>) -> PyResult<&'static str> {
    if val.is_none() {
        return Ok("null");
    }
    if val.is_instance_of::<PyBool>() {
        return Ok("boolean");
    }
    if val.is_instance_of::<PyString>() {
        return Ok("string");
    }
    if val.is_instance_of::<PyInt>() || val.is_instance_of::<PyFloat>() {
        return Ok("number");
    }
    if val.is_instance_of::<PyList>() || val.is_instance_of::<pyo3::types::PyTuple>() {
        return Ok("array");
    }
    if val.is_instance_of::<PyDict>() {
        return Ok("object");
    }
    if val.is_instance_of::<PyRustExpression>() {
        return Ok("expref");
    }
    if py_is_actual_number(py, val)? {
        return Ok("number");
    }
    if is_custom_sequence(py, val)? {
        return Ok("array");
    }
    if is_custom_mapping(py, val)? {
        return Ok("object");
    }
    Ok("unknown")
}

fn fn_abs<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "abs", 1, args.len())?;
    let val = args[0].as_val(py, "abs", &["number"])?;
    if !py_is_actual_number(py, val)? {
        let actual = jmespath_type_name(py, val)?;
        return Err(py_type_error(py, "abs", val, actual, &["number"]));
    }
    if val.is_instance_of::<PyInt>() {
        if let Ok(i) = val.extract::<i64>() {
            if let Some(a) = i.checked_abs() {
                return Ok(a.into_pyobject(py)?.into_any());
            }
        }
    } else if let Ok(f) = val.cast::<PyFloat>() {
        return Ok(f.value().abs().into_pyobject(py)?.into_any());
    }
    val.abs()
}

fn fn_avg<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "avg", 1, args.len())?;
    let val = args[0].as_val(py, "avg", &["array-number"])?;
    let Some(items) = extract_array_items(py, val)? else {
        let actual = jmespath_type_name(py, val)?;
        return Err(py_type_error(py, "avg", val, actual, &["array-number"]));
    };
    let mut sum = 0.0_f64;
    for item in &items {
        if !py_is_actual_number(py, item)? {
            let actual = jmespath_type_name(py, item)?;
            return Err(py_type_error(py, "avg", item, actual, &["array-number"]));
        }
        sum += item.extract::<f64>()?;
    }
    if items.is_empty() {
        Ok(py.None().into_bound(py))
    } else {
        Ok((sum / (items.len() as f64)).into_pyobject(py)?.into_any())
    }
}

fn fn_ceil_or_floor<'py>(
    py: Python<'py>,
    name: &str,
    args: &[PyArg<'_, 'py>],
    is_ceil: bool,
) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, name, 1, args.len())?;
    let val = args[0].as_val(py, name, &["number"])?;
    if !py_is_actual_number(py, val)? {
        let actual = jmespath_type_name(py, val)?;
        return Err(py_type_error(py, name, val, actual, &["number"]));
    }
    if val.is_instance_of::<PyInt>() {
        return Ok(val.clone());
    }
    if let Ok(f) = val.cast::<PyFloat>() {
        let v = if is_ceil {
            f.value().ceil()
        } else {
            f.value().floor()
        };
        if v.is_finite() && v >= (i64::MIN as f64) && v <= (i64::MAX as f64) {
            return Ok((v as i64).into_pyobject(py)?.into_any());
        }
    }
    let math = py.import("math")?;
    let func_name = if is_ceil { "ceil" } else { "floor" };
    math.getattr(func_name)?.call1((val,))
}

fn fn_contains<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "contains", 2, args.len())?;
    let subject = args[0].as_val(py, "contains", &["array", "string"])?;
    let needle = args[1].as_val(py, "contains", &[])?;
    if let Ok(s) = subject.cast::<PyString>() {
        let found = if let Ok(n) = needle.cast::<PyString>() {
            s.to_cow()?.contains(n.to_cow()?.as_ref())
        } else {
            false
        };
        return Ok(PyBool::new(py, found).to_owned().into_any());
    }
    if let Some(items) = extract_array_items(py, subject)? {
        for item in &items {
            if py_jmespath_eq(py, item, needle)? {
                return Ok(PyBool::new(py, true).to_owned().into_any());
            }
        }
        return Ok(PyBool::new(py, false).to_owned().into_any());
    }
    let actual = jmespath_type_name(py, subject)?;
    Err(py_type_error(
        py,
        "contains",
        subject,
        actual,
        &["array", "string"],
    ))
}

fn fn_starts_or_ends_with<'py>(
    py: Python<'py>,
    name: &str,
    args: &[PyArg<'_, 'py>],
    is_starts: bool,
) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, name, 2, args.len())?;
    let subject = args[0].as_val(py, name, &["string"])?;
    let Ok(s) = subject.cast::<PyString>() else {
        let actual = jmespath_type_name(py, subject)?;
        return Err(py_type_error(py, name, subject, actual, &["string"]));
    };
    let needle = args[1].as_val(py, name, &["string"])?;
    let Ok(n) = needle.cast::<PyString>() else {
        let actual = jmespath_type_name(py, needle)?;
        return Err(py_type_error(py, name, needle, actual, &["string"]));
    };
    let matched = if is_starts {
        s.to_cow()?.starts_with(n.to_cow()?.as_ref())
    } else {
        s.to_cow()?.ends_with(n.to_cow()?.as_ref())
    };
    Ok(PyBool::new(py, matched).to_owned().into_any())
}

fn fn_join<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "join", 2, args.len())?;
    let sep_val = args[0].as_val(py, "join", &["string"])?;
    let Ok(sep) = sep_val.cast::<PyString>() else {
        let actual = jmespath_type_name(py, sep_val)?;
        return Err(py_type_error(py, "join", sep_val, actual, &["string"]));
    };
    let arr_val = args[1].as_val(py, "join", &["array-string"])?;
    let Some(items) = extract_array_items(py, arr_val)? else {
        let actual = jmespath_type_name(py, arr_val)?;
        return Err(py_type_error(
            py,
            "join",
            arr_val,
            actual,
            &["array-string"],
        ));
    };
    let mut parts: Vec<String> = Vec::with_capacity(items.len());
    for item in &items {
        let Ok(s) = item.cast::<PyString>() else {
            let actual = jmespath_type_name(py, item)?;
            return Err(py_type_error(py, "join", item, actual, &["array-string"]));
        };
        parts.push(s.to_cow()?.into_owned());
    }
    let joined = parts.join(sep.to_cow()?.as_ref());
    Ok(joined.into_pyobject(py)?.into_any())
}

fn fn_keys<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "keys", 1, args.len())?;
    let val = args[0].as_val(py, "keys", &["object"])?;
    if let Ok(dict) = val.cast::<PyDict>() {
        return Ok(dict.keys().into_any());
    }
    if is_custom_mapping(py, val)? {
        let keys_obj = val.call_method0("keys")?;
        let out = PyList::empty(py);
        for k in keys_obj.try_iter()? {
            out.append(k?)?;
        }
        return Ok(out.into_any());
    }
    let actual = jmespath_type_name(py, val)?;
    Err(py_type_error(py, "keys", val, actual, &["object"]))
}

fn fn_values<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "values", 1, args.len())?;
    let val = args[0].as_val(py, "values", &["object"])?;
    if let Ok(dict) = val.cast::<PyDict>() {
        return Ok(dict.values().into_any());
    }
    if is_custom_mapping(py, val)? {
        let vals_obj = val.call_method0("values")?;
        let out = PyList::empty(py);
        for v in vals_obj.try_iter()? {
            out.append(v?)?;
        }
        return Ok(out.into_any());
    }
    let actual = jmespath_type_name(py, val)?;
    Err(py_type_error(py, "values", val, actual, &["object"]))
}

fn fn_length<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "length", 1, args.len())?;
    let val = args[0].as_val(py, "length", &["string", "array", "object"])?;
    if let Ok(s) = val.cast::<PyString>() {
        return Ok(s.len()?.into_pyobject(py)?.into_any());
    }
    if let Ok(l) = val.cast::<PyList>() {
        return Ok(l.len().into_pyobject(py)?.into_any());
    }
    if let Ok(d) = val.cast::<PyDict>() {
        return Ok(d.len().into_pyobject(py)?.into_any());
    }
    if let Ok(t) = val.cast::<pyo3::types::PyTuple>() {
        return Ok(t.len().into_pyobject(py)?.into_any());
    }
    if is_custom_sequence(py, val)? || is_custom_mapping(py, val)? {
        return Ok(val.len()?.into_pyobject(py)?.into_any());
    }
    let actual = jmespath_type_name(py, val)?;
    Err(py_type_error(
        py,
        "length",
        val,
        actual,
        &["string", "array", "object"],
    ))
}

fn fn_map<'py>(
    py: Python<'py>,
    args: &[PyArg<'_, 'py>],
    opts: &EvalOptions<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "map", 2, args.len())?;
    let expref = args[0].as_expref(py, "map")?;
    let arr_val = args[1].as_val(py, "map", &["array"])?;
    let Some(items) = extract_array_items(py, arr_val)? else {
        let actual = jmespath_type_name(py, arr_val)?;
        return Err(py_type_error(py, "map", arr_val, actual, &["array"]));
    };
    let out = PyList::empty(py);
    for elem in &items {
        out.append(eval_py(py, expref, elem, opts)?)?;
    }
    Ok(out.into_any())
}

fn fn_min_or_max<'py>(
    py: Python<'py>,
    name: &str,
    args: &[PyArg<'_, 'py>],
    is_max: bool,
) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, name, 1, args.len())?;
    let val = args[0].as_val(py, name, &["array-number", "array-string"])?;
    let Some(items) = extract_array_items(py, val)? else {
        let actual = jmespath_type_name(py, val)?;
        return Err(py_type_error(
            py,
            name,
            val,
            actual,
            &["array-number", "array-string"],
        ));
    };
    if items.is_empty() {
        return Ok(py.None().into_bound(py));
    }
    let expect_num = if py_is_actual_number(py, &items[0])? {
        true
    } else if items[0].is_instance_of::<PyString>() {
        false
    } else {
        let actual = jmespath_type_name(py, &items[0])?;
        return Err(py_type_error(
            py,
            name,
            &items[0],
            actual,
            &["array-number", "array-string"],
        ));
    };
    let mut best = &items[0];
    for item in &items[1..] {
        let ok = if expect_num {
            py_is_actual_number(py, item)?
        } else {
            item.is_instance_of::<PyString>()
        };
        if !ok {
            let actual = jmespath_type_name(py, item)?;
            return Err(py_type_error(
                py,
                name,
                item,
                actual,
                &["array-number", "array-string"],
            ));
        }
        if let Some(ord) = py_jmespath_ord(py, item, best)? {
            if (is_max && ord == Ordering::Greater) || (!is_max && ord == Ordering::Less) {
                best = item;
            }
        }
    }
    Ok(best.clone())
}

fn fn_min_or_max_by<'py>(
    py: Python<'py>,
    name: &str,
    args: &[PyArg<'_, 'py>],
    opts: &EvalOptions<'py>,
    is_max: bool,
) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, name, 2, args.len())?;
    let arr_val = args[0].as_val(py, name, &["array"])?;
    let Some(items) = extract_array_items(py, arr_val)? else {
        let actual = jmespath_type_name(py, arr_val)?;
        return Err(py_type_error(py, name, arr_val, actual, &["array"]));
    };
    let expref = args[1].as_expref(py, name)?;
    if items.is_empty() {
        return Ok(py.None().into_bound(py));
    }
    let first_key = eval_py(py, expref, &items[0], opts)?;
    let expect_num = if py_is_actual_number(py, &first_key)? {
        true
    } else if first_key.is_instance_of::<PyString>() {
        false
    } else {
        let actual = jmespath_type_name(py, &first_key)?;
        return Err(py_type_error(
            py,
            name,
            &first_key,
            actual,
            &["number", "string"],
        ));
    };
    let expected_slice: &[&str] = if expect_num { &["number"] } else { &["string"] };
    let mut best_key = first_key;
    let mut best_elem = &items[0];
    for elem in &items[1..] {
        let key = eval_py(py, expref, elem, opts)?;
        let ok = if expect_num {
            py_is_actual_number(py, &key)?
        } else {
            key.is_instance_of::<PyString>()
        };
        if !ok {
            let actual = jmespath_type_name(py, &key)?;
            return Err(py_type_error(py, name, &key, actual, expected_slice));
        }
        if let Some(ord) = py_jmespath_ord(py, &key, &best_key)? {
            if (is_max && ord == Ordering::Greater) || (!is_max && ord == Ordering::Less) {
                best_key = key;
                best_elem = elem;
            }
        }
    }
    Ok(best_elem.clone())
}

fn fn_merge<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_variadic_arity(py, "merge", 1, args.len())?;
    let merged = PyDict::new(py);
    for arg in args {
        let val = arg.as_val(py, "merge", &["object"])?;
        if let Ok(dict) = val.cast::<PyDict>() {
            merged.update(dict.as_mapping())?;
        } else if is_custom_mapping(py, val)? {
            let items = val.call_method0("items")?;
            for pair in items.try_iter()? {
                let pair_obj = pair?;
                let k = pair_obj.get_item(0)?;
                let v = pair_obj.get_item(1)?;
                merged.set_item(k, v)?;
            }
        } else {
            let actual = jmespath_type_name(py, val)?;
            return Err(py_type_error(py, "merge", val, actual, &["object"]));
        }
    }
    Ok(merged.into_any())
}

fn fn_not_null<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_variadic_arity(py, "not_null", 1, args.len())?;
    for arg in args {
        let val = arg.as_val(py, "not_null", &[])?;
        if !val.is_none() {
            return Ok(val.clone());
        }
    }
    Ok(py.None().into_bound(py))
}

fn fn_reverse<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "reverse", 1, args.len())?;
    let val = args[0].as_val(py, "reverse", &["array", "string"])?;
    if let Ok(s) = val.cast::<PyString>() {
        let rev: String = s.to_cow()?.chars().rev().collect();
        return Ok(rev.into_pyobject(py)?.into_any());
    }
    if let Some(items) = extract_array_items(py, val)? {
        let out = PyList::empty(py);
        for item in items.into_iter().rev() {
            out.append(item)?;
        }
        return Ok(out.into_any());
    }
    let actual = jmespath_type_name(py, val)?;
    Err(py_type_error(
        py,
        "reverse",
        val,
        actual,
        &["array", "string"],
    ))
}

fn fn_sort<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "sort", 1, args.len())?;
    let val = args[0].as_val(py, "sort", &["array-string", "array-number"])?;
    let Some(mut items) = extract_array_items(py, val)? else {
        let actual = jmespath_type_name(py, val)?;
        return Err(py_type_error(
            py,
            "sort",
            val,
            actual,
            &["array-string", "array-number"],
        ));
    };
    if items.is_empty() {
        return Ok(PyList::empty(py).into_any());
    }
    let expect_num = if py_is_actual_number(py, &items[0])? {
        true
    } else if items[0].is_instance_of::<PyString>() {
        false
    } else {
        let actual = jmespath_type_name(py, &items[0])?;
        return Err(py_type_error(
            py,
            "sort",
            &items[0],
            actual,
            &["array-string", "array-number"],
        ));
    };
    for item in &items {
        let ok = if expect_num {
            py_is_actual_number(py, item)?
        } else {
            item.is_instance_of::<PyString>()
        };
        if !ok {
            let actual = jmespath_type_name(py, item)?;
            return Err(py_type_error(
                py,
                "sort",
                item,
                actual,
                &["array-string", "array-number"],
            ));
        }
    }
    let mut sort_err: Option<PyErr> = None;
    items.sort_by(|a, b| {
        if sort_err.is_some() {
            return Ordering::Equal;
        }
        match py_jmespath_ord(py, a, b) {
            Ok(Some(ord)) => ord,
            Ok(None) => Ordering::Equal,
            Err(e) => {
                sort_err = Some(e);
                Ordering::Equal
            }
        }
    });
    if let Some(e) = sort_err {
        return Err(e);
    }
    let out = PyList::empty(py);
    for item in items {
        out.append(item)?;
    }
    Ok(out.into_any())
}

fn fn_sort_by<'py>(
    py: Python<'py>,
    args: &[PyArg<'_, 'py>],
    opts: &EvalOptions<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "sort_by", 2, args.len())?;
    let arr_val = args[0].as_val(py, "sort_by", &["array"])?;
    let Some(items) = extract_array_items(py, arr_val)? else {
        let actual = jmespath_type_name(py, arr_val)?;
        return Err(py_type_error(py, "sort_by", arr_val, actual, &["array"]));
    };
    let expref = args[1].as_expref(py, "sort_by")?;
    if items.is_empty() {
        return Ok(PyList::empty(py).into_any());
    }
    let first_key = eval_py(py, expref, &items[0], opts)?;
    let expect_num = if py_is_actual_number(py, &first_key)? {
        true
    } else if first_key.is_instance_of::<PyString>() {
        false
    } else {
        let actual = jmespath_type_name(py, &first_key)?;
        return Err(py_type_error(
            py,
            "sort_by",
            &items[0],
            actual,
            &["string", "number"],
        ));
    };
    let expected_slice: &[&str] = if expect_num { &["number"] } else { &["string"] };
    let mut keyed: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)> = Vec::with_capacity(items.len());
    keyed.push((first_key, items[0].clone()));
    for elem in &items[1..] {
        let key = eval_py(py, expref, elem, opts)?;
        let ok = if expect_num {
            py_is_actual_number(py, &key)?
        } else {
            key.is_instance_of::<PyString>()
        };
        if !ok {
            let actual = jmespath_type_name(py, &key)?;
            return Err(py_type_error(py, "sort_by", &key, actual, expected_slice));
        }
        keyed.push((key, elem.clone()));
    }
    let mut sort_err: Option<PyErr> = None;
    keyed.sort_by(|(ka, _), (kb, _)| {
        if sort_err.is_some() {
            return Ordering::Equal;
        }
        match py_jmespath_ord(py, ka, kb) {
            Ok(Some(ord)) => ord,
            Ok(None) => Ordering::Equal,
            Err(e) => {
                sort_err = Some(e);
                Ordering::Equal
            }
        }
    });
    if let Some(e) = sort_err {
        return Err(e);
    }
    let out = PyList::empty(py);
    for (_, elem) in keyed {
        out.append(elem)?;
    }
    Ok(out.into_any())
}

fn fn_sum<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "sum", 1, args.len())?;
    let val = args[0].as_val(py, "sum", &["array-number"])?;
    let Some(items) = extract_array_items(py, val)? else {
        let actual = jmespath_type_name(py, val)?;
        return Err(py_type_error(py, "sum", val, actual, &["array-number"]));
    };
    let mut int_sum: i128 = 0;
    let mut float_sum: f64 = 0.0;
    let mut mode: u8 = 0; // 0 = int, 1 = float, 2 = py fallback
    let mut py_acc: Option<Bound<'py, PyAny>> = None;

    for item in &items {
        if !py_is_actual_number(py, item)? {
            let actual = jmespath_type_name(py, item)?;
            return Err(py_type_error(py, "sum", item, actual, &["array-number"]));
        }
        match mode {
            0 => {
                if item.is_instance_of::<PyInt>() {
                    if let Ok(i) = item.extract::<i64>() {
                        if let Some(next) = int_sum.checked_add(i as i128) {
                            int_sum = next;
                            continue;
                        }
                    }
                    mode = 2;
                    let cur = int_sum.into_pyobject(py)?.into_any();
                    py_acc = Some(cur.add(item)?);
                } else if let Ok(f) = item.cast::<PyFloat>() {
                    mode = 1;
                    float_sum = (int_sum as f64) + f.value();
                } else {
                    mode = 2;
                    let cur = int_sum.into_pyobject(py)?.into_any();
                    py_acc = Some(cur.add(item)?);
                }
            }
            1 => {
                if let Ok(f) = item.cast::<PyFloat>() {
                    float_sum += f.value();
                } else if let Ok(i) = item.extract::<i64>() {
                    float_sum += i as f64;
                } else {
                    mode = 2;
                    let cur = float_sum.into_pyobject(py)?.into_any();
                    py_acc = Some(cur.add(item)?);
                }
            }
            _ => {
                if let Some(acc) = py_acc {
                    py_acc = Some(acc.add(item)?);
                }
            }
        }
    }

    match mode {
        0 => Ok(int_sum.into_pyobject(py)?.into_any()),
        1 => Ok(float_sum.into_pyobject(py)?.into_any()),
        _ => Ok(py_acc.unwrap_or_else(|| 0_i64.into_pyobject(py).unwrap().into_any())),
    }
}

fn fn_to_array<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "to_array", 1, args.len())?;
    let val = args[0].as_val(py, "to_array", &[])?;
    if val.is_instance_of::<PyList>() {
        return Ok(val.clone());
    }
    if let Some(items) = extract_array_items(py, val)? {
        let out = PyList::empty(py);
        for item in items {
            out.append(item)?;
        }
        return Ok(out.into_any());
    }
    let out = PyList::empty(py);
    out.append(val)?;
    Ok(out.into_any())
}

fn fn_to_string<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "to_string", 1, args.len())?;
    let val = args[0].as_val(py, "to_string", &[])?;
    if val.is_instance_of::<PyString>() {
        return Ok(val.clone());
    }
    let mut buf = String::new();
    write_py_as_json(py, val, &mut buf)?;
    Ok(buf.into_pyobject(py)?.into_any())
}

fn write_py_as_json(py: Python<'_>, val: &Bound<'_, PyAny>, out: &mut String) -> PyResult<()> {
    if val.is_none() {
        out.push_str("null");
    } else if val.is_instance_of::<PyBool>() {
        out.push_str(if val.is_truthy()? { "true" } else { "false" });
    } else if val.is_instance_of::<PyInt>() {
        if let Ok(i) = val.extract::<i64>() {
            out.push_str(&i.to_string());
        } else {
            out.push_str(val.str()?.to_cow()?.as_ref());
        }
    } else if let Ok(f) = val.cast::<PyFloat>() {
        let fv = f.value();
        if fv.is_nan() {
            out.push_str("NaN");
        } else if fv.is_infinite() {
            out.push_str(if fv.is_sign_positive() {
                "Infinity"
            } else {
                "-Infinity"
            });
        } else {
            let s = fv.to_string();
            out.push_str(&s);
            if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                out.push_str(".0");
            }
        }
    } else if let Ok(s) = val.cast::<PyString>() {
        let escaped =
            serde_json::to_string(s.to_cow()?.as_ref()).unwrap_or_else(|_| "\"\"".to_string());
        out.push_str(&escaped);
    } else if let Some(items) = extract_array_items(py, val)? {
        out.push('[');
        for (idx, item) in items.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            write_py_as_json(py, item, out)?;
        }
        out.push(']');
    } else if let Ok(dict) = val.cast::<PyDict>() {
        out.push('{');
        for (idx, (k, v)) in dict.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let ks = k.str()?;
            let escaped =
                serde_json::to_string(ks.to_cow()?.as_ref()).unwrap_or_else(|_| "\"\"".to_string());
            out.push_str(&escaped);
            out.push(':');
            write_py_as_json(py, &v, out)?;
        }
        out.push('}');
    } else {
        // Fallback matching `json.dumps(..., default=str)` (e.g. datetime objects).
        let s = val.str()?;
        let escaped =
            serde_json::to_string(s.to_cow()?.as_ref()).unwrap_or_else(|_| "\"\"".to_string());
        out.push_str(&escaped);
    }
    Ok(())
}

fn fn_to_number<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "to_number", 1, args.len())?;
    let val = args[0].as_val(py, "to_number", &[])?;
    if val.is_none()
        || val.is_instance_of::<PyBool>()
        || val.is_instance_of::<PyList>()
        || val.is_instance_of::<PyDict>()
        || val.is_instance_of::<pyo3::types::PyTuple>()
    {
        return Ok(py.None().into_bound(py));
    }
    if val.is_instance_of::<PyInt>() || val.is_instance_of::<PyFloat>() {
        return Ok(val.clone());
    }
    if let Ok(s) = val.cast::<PyString>() {
        let owned = s.to_cow()?;
        let raw = owned.trim();
        if raw.is_empty() {
            return Ok(py.None().into_bound(py));
        }
        if let Ok(i) = raw.parse::<i64>() {
            return Ok(i.into_pyobject(py)?.into_any());
        }
        // Try Python int() for arbitrary-precision integers (reject floats/non-ints).
        let builtins = py.import("builtins")?;
        if let Ok(py_int) = builtins.getattr("int")?.call1((val,)) {
            return Ok(py_int);
        }
        if let Ok(f) = raw.parse::<f64>() {
            if f.is_finite() {
                return Ok(f.into_pyobject(py)?.into_any());
            }
        }
        return Ok(py.None().into_bound(py));
    }
    if py_is_actual_number(py, val)? {
        return Ok(val.clone());
    }
    Ok(py.None().into_bound(py))
}

fn fn_type<'py>(py: Python<'py>, args: &[PyArg<'_, 'py>]) -> PyResult<Bound<'py, PyAny>> {
    check_arity(py, "type", 1, args.len())?;
    let val = args[0].as_val(py, "type", &[])?;
    let name = jmespath_type_name(py, val)?;
    if name == "unknown" {
        Ok(py.None().into_bound(py))
    } else {
        Ok(name.into_pyobject(py)?.into_any())
    }
}
