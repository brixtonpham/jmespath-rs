//! `jmespath-rs`: fast, safe, drop-in Rust replacement for Python's `jmespath`.

#![forbid(unsafe_code)]

pub mod ast;
pub mod error;
#[cfg(feature = "python")]
pub mod eval;
#[cfg(feature = "python")]
pub mod functions;
pub mod json_eval;
pub mod lexer;
pub mod parser;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::Value;

use crate::ast::Ast;
use crate::error::JmesPathError;

/// Default maximum size of the compiled-expression LRU cache (matches `Parser._MAX_SIZE`).
pub const CACHE_MAX_SIZE: usize = 512;

#[derive(Debug, Clone)]
pub struct CachedParse {
    pub ast: Arc<Ast>,
    pub had_deprecated_literal: bool,
}

struct ExprLruCache {
    entries: HashMap<String, (u64, Arc<CachedParse>)>,
    tick: u64,
    capacity: usize,
}

impl ExprLruCache {
    fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(capacity.min(64)),
            tick: 0,
            capacity,
        }
    }

    fn get(&mut self, key: &str) -> Option<Arc<CachedParse>> {
        if let Some((last_used, val)) = self.entries.get_mut(key) {
            self.tick = self.tick.wrapping_add(1);
            *last_used = self.tick;
            Some(Arc::clone(val))
        } else {
            None
        }
    }

    fn insert(&mut self, key: String, value: Arc<CachedParse>) {
        if self.entries.len() >= self.capacity && !self.entries.contains_key(&key) {
            if let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, (used, _))| *used)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&oldest_key);
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.entries.insert(key, (self.tick, value));
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.tick = 0;
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

static PARSE_CACHE: OnceLock<Mutex<ExprLruCache>> = OnceLock::new();

fn cache() -> &'static Mutex<ExprLruCache> {
    PARSE_CACHE.get_or_init(|| Mutex::new(ExprLruCache::new(CACHE_MAX_SIZE)))
}

/// Compile (or retrieve from the thread-safe bounded LRU cache) a JMESPath expression.
pub fn compile_cached(expression: &str) -> Result<Arc<CachedParse>, JmesPathError> {
    if let Ok(mut guard) = cache().lock() {
        if let Some(hit) = guard.get(expression) {
            return Ok(hit);
        }
    }
    let parsed = parser::parse(expression)?;
    let entry = Arc::new(CachedParse {
        ast: Arc::new(parsed.ast),
        had_deprecated_literal: parsed.had_deprecated_literal,
    });
    if let Ok(mut guard) = cache().lock() {
        guard.insert(expression.to_string(), Arc::clone(&entry));
    }
    Ok(entry)
}

/// Clear the global expression compilation cache.
pub fn purge_cache() {
    if let Ok(mut guard) = cache().lock() {
        guard.clear();
    }
}

/// Return the current number of cached compiled expressions.
pub fn cache_len() -> usize {
    cache().lock().map(|g| g.len()).unwrap_or(0)
}

/// Evaluate a JMESPath expression directly against raw UTF-8 JSON bytes in pure Rust.
pub fn search_json_bytes(expression: &str, json_bytes: &[u8]) -> Result<Value, JmesPathError> {
    let compiled = compile_cached(expression)?;
    json_eval::eval_json_bytes(&compiled.ast, json_bytes)
}

#[cfg(feature = "python")]
mod py_bindings {
    use super::*;
    use crate::ast::{json_value_to_py, json_value_to_py_with_dict_cls};
    use crate::eval::{eval_py, EvalOptions, PyRustExpression};
    use crate::lexer::{tokenize as rust_tokenize, TokenValue};
    use pyo3::exceptions::PyTypeError;
    use pyo3::prelude::*;
    use pyo3::types::{PyBytes, PyDict, PyList, PyString};

    fn emit_deprecated_literal_warning(py: Python<'_>) -> PyResult<()> {
        let warnings = py.import("warnings")?;
        let builtins = py.import("builtins")?;
        let warn_cls = builtins.getattr("PendingDeprecationWarning")?;
        warnings.call_method1("warn", ("deprecated string literal syntax", warn_cls))?;
        Ok(())
    }

    fn extract_json_bytes(data: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
        if let Ok(b) = data.cast::<PyBytes>() {
            return Ok(b.as_bytes().to_vec());
        }
        if let Ok(s) = data.cast::<PyString>() {
            return Ok(s.to_cow()?.as_bytes().to_vec());
        }
        Err(PyTypeError::new_err(
            "search_json() expects bytes or str as JSON data",
        ))
    }

    fn eval_compiled_json<'py>(
        py: Python<'py>,
        ast: &Arc<Ast>,
        data: &Bound<'py, PyAny>,
        options: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let opts = EvalOptions::from_py_options(options)?;
        let raw_bytes = extract_json_bytes(data)?;

        if opts.custom_functions.is_some() {
            let parsed_json: Value =
                py.detach(|| serde_json::from_slice(&raw_bytes))
                    .map_err(|e| {
                        JmesPathError::InvalidValue {
                            message: format!("Invalid JSON input: {e}"),
                        }
                        .into_py_err(py)
                    })?;
            let py_data = json_value_to_py_with_dict_cls(py, &parsed_json, opts.dict_cls.as_ref())?;
            return eval_py(py, ast, &py_data, &opts);
        }

        let ast_clone = Arc::clone(ast);
        let result: Result<Value, JmesPathError> =
            py.detach(move || json_eval::eval_json_bytes(&ast_clone, &raw_bytes));
        match result {
            Ok(val) => json_value_to_py_with_dict_cls(py, &val, opts.dict_cls.as_ref()),
            Err(err) => Err(err.into_py_err(py)),
        }
    }

    /// Compiled JMESPath expression backed by an immutable Rust AST (`Arc<Ast>`).
    /// Holds zero Python object references, eliminating reference cycles.
    #[pyclass(name = "CompiledExpression", frozen)]
    pub struct CompiledExpression {
        expression: String,
        parsed: Arc<CachedParse>,
    }

    #[pymethods]
    impl CompiledExpression {
        #[getter]
        fn expression(&self) -> &str {
            &self.expression
        }

        #[getter]
        fn parsed<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            self.parsed.ast.to_py_dict(py)
        }

        #[pyo3(signature = (value, options=None))]
        fn search<'py>(
            &self,
            py: Python<'py>,
            value: &Bound<'py, PyAny>,
            options: Option<&Bound<'py, PyAny>>,
        ) -> PyResult<Bound<'py, PyAny>> {
            let opts = EvalOptions::from_py_options(options)?;
            eval_py(py, &self.parsed.ast, value, &opts)
        }

        #[pyo3(signature = (data, options=None))]
        fn search_json<'py>(
            &self,
            py: Python<'py>,
            data: &Bound<'py, PyAny>,
            options: Option<&Bound<'py, PyAny>>,
        ) -> PyResult<Bound<'py, PyAny>> {
            eval_compiled_json(py, &self.parsed.ast, data, options)
        }

        fn _render_dot_file(&self) -> String {
            self.parsed.ast.render_dot()
        }

        fn __repr__<'py>(&self, py: Python<'py>) -> PyResult<String> {
            let dict = self.parsed.ast.to_py_dict(py)?;
            Ok(dict.repr()?.to_cow()?.into_owned())
        }
    }

    #[pyfunction]
    fn compile(py: Python<'_>, expression: &str) -> PyResult<CompiledExpression> {
        let entry = compile_cached(expression).map_err(|e| e.into_py_err(py))?;
        if entry.had_deprecated_literal {
            emit_deprecated_literal_warning(py)?;
        }
        Ok(CompiledExpression {
            expression: expression.to_string(),
            parsed: entry,
        })
    }

    #[pyfunction]
    #[pyo3(signature = (expression, data, options=None))]
    fn search<'py>(
        py: Python<'py>,
        expression: &str,
        data: &Bound<'py, PyAny>,
        options: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let entry = compile_cached(expression).map_err(|e| e.into_py_err(py))?;
        if entry.had_deprecated_literal {
            emit_deprecated_literal_warning(py)?;
        }
        let opts = EvalOptions::from_py_options(options)?;
        eval_py(py, &entry.ast, data, &opts)
    }

    #[pyfunction]
    #[pyo3(signature = (expression, data, options=None))]
    fn search_json<'py>(
        py: Python<'py>,
        expression: &str,
        data: &Bound<'py, PyAny>,
        options: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let entry = compile_cached(expression).map_err(|e| e.into_py_err(py))?;
        if entry.had_deprecated_literal {
            emit_deprecated_literal_warning(py)?;
        }
        eval_compiled_json(py, &entry.ast, data, options)
    }

    #[pyfunction]
    fn tokenize<'py>(py: Python<'py>, expression: &str) -> PyResult<Bound<'py, PyList>> {
        let lexed = rust_tokenize(expression).map_err(|e| e.into_py_err(py))?;
        if lexed.had_deprecated_literal {
            emit_deprecated_literal_warning(py)?;
        }
        let out = PyList::empty(py);
        for tok in lexed.tokens {
            let d = PyDict::new(py);
            d.set_item("type", tok.kind.as_str())?;
            match tok.value {
                TokenValue::Str(s) => d.set_item("value", s)?,
                TokenValue::Number(n) => d.set_item("value", n)?,
                TokenValue::Json(v) => d.set_item("value", json_value_to_py(py, &v)?)?,
            }
            d.set_item("start", tok.start)?;
            d.set_item("end", tok.end)?;
            out.append(d)?;
        }
        Ok(out)
    }

    #[pyfunction(name = "purge_cache")]
    fn py_purge_cache() {
        super::purge_cache();
    }

    #[pyfunction(name = "cache_len")]
    fn py_cache_len() -> usize {
        super::cache_len()
    }

    #[pymodule(gil_used = false)]
    fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<CompiledExpression>()?;
        m.add_class::<PyRustExpression>()?;
        m.add_function(wrap_pyfunction!(compile, m)?)?;
        m.add_function(wrap_pyfunction!(search, m)?)?;
        m.add_function(wrap_pyfunction!(search_json, m)?)?;
        m.add_function(wrap_pyfunction!(tokenize, m)?)?;
        m.add_function(wrap_pyfunction!(py_purge_cache, m)?)?;
        m.add_function(wrap_pyfunction!(py_cache_len, m)?)?;
        m.add("CACHE_MAX_SIZE", CACHE_MAX_SIZE)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_basic_json_search() {
        let data = br#"{"foo": {"bar": [{"name": "a", "age": 10}, {"name": "b", "age": 30}]}}"#;
        let res = search_json_bytes("foo.bar[?age > `20`].name | [0]", data).unwrap();
        assert_eq!(res, json!("b"));
    }

    #[test]
    fn test_dot_rendering() {
        let parsed = parser::parse("foo.bar").unwrap();
        assert_eq!(
            parsed.ast.render_dot(),
            "digraph AST {\nsubexpression1 [label=\"subexpression()\"]\n  subexpression1 -> field2\nfield2 [label=\"field(foo)\"]\n  subexpression1 -> field3\nfield3 [label=\"field(bar)\"]\n}"
        );
    }

    #[test]
    fn test_lru_cache_eviction() {
        purge_cache();
        for i in 0..(CACHE_MAX_SIZE + 25) {
            let expr = format!("field_{i}");
            let _ = compile_cached(&expr).unwrap();
        }
        assert!(cache_len() <= CACHE_MAX_SIZE);
        purge_cache();
        assert_eq!(cache_len(), 0);
    }

    #[test]
    fn test_zero_step_slice_error() {
        let err = search_json_bytes("foo[0:5:0]", br#"{"foo": [1, 2, 3]}"#).unwrap_err();
        assert!(matches!(err, JmesPathError::InvalidValue { .. }));
    }

    #[test]
    fn test_unicode_length_and_reverse() {
        let data = r#"{"s": "a✓b"}"#.as_bytes();
        assert_eq!(search_json_bytes("length(s)", data).unwrap(), json!(3));
        assert_eq!(search_json_bytes("reverse(s)", data).unwrap(), json!("b✓a"));
    }

    #[test]
    fn test_arbitrary_precision_integers_in_search_json() {
        let pos = "99999999999999999999999999";
        let neg = "-99999999999999999999999999";
        let data = format!(r#"{{"pos": {pos}, "neg": {neg}, "pos2": {pos}}}"#);
        let bytes = data.as_bytes();

        let out_pos = search_json_bytes("pos", bytes).unwrap();
        assert_eq!(out_pos.as_number().unwrap().as_str(), pos);

        let out_neg = search_json_bytes("neg", bytes).unwrap();
        assert_eq!(out_neg.as_number().unwrap().as_str(), neg);

        assert_eq!(
            search_json_bytes("pos == pos2", bytes).unwrap(),
            json!(true)
        );
        assert_eq!(search_json_bytes("pos > neg", bytes).unwrap(), json!(true));
        assert_eq!(search_json_bytes("neg < `0`", bytes).unwrap(), json!(true));
        assert_eq!(
            search_json_bytes("abs(neg)", bytes)
                .unwrap()
                .as_number()
                .unwrap()
                .as_str(),
            pos
        );
    }
}
