import collections
import decimal
import gc
import json
import os
import sys
import threading
import types
from collections import OrderedDict
from datetime import datetime

import jmespath_rs
import pytest
from jmespath_rs import Options, ParsedResult, exceptions, functions, parser

from tests.conftest import ALIASED_JMESPATH_MODULES, REAL_JMESPATH_MODULES

UPSTREAM_DIR = os.path.join(os.path.dirname(__file__), "upstream")


def _load_all_compliance_cases(kind: str):
    cases = []
    for sub in ("compliance", "legacy"):
        folder = os.path.join(UPSTREAM_DIR, sub)
        for fname in sorted(os.listdir(folder)):
            if not fname.endswith(".json"):
                continue
            path = os.path.join(folder, fname)
            with open(path, encoding="utf-8") as fh:
                suites = json.load(fh, object_pairs_hook=OrderedDict)
            for suite in suites:
                given = suite["given"]
                raw_bytes = json.dumps(given).encode("utf-8")
                for case in suite["cases"]:
                    if kind == "result" and "result" in case:
                        cases.append((raw_bytes, case["expression"], case["result"], fname))
                    elif kind == "error" and "error" in case:
                        cases.append((raw_bytes, case["expression"], case["error"], fname))
    return cases


@pytest.mark.parametrize(
    "raw_bytes, expression, expected, filename",
    _load_all_compliance_cases("result"),
)
def test_search_json_compliance_results(raw_bytes, expression, expected, filename):
    actual = jmespath_rs.search_json(
        expression, raw_bytes, options=Options(dict_cls=OrderedDict)
    )
    assert actual == expected, f"({filename}) {expression!r}: {actual!r} != {expected!r}"


@pytest.mark.parametrize(
    "raw_bytes, expression, error_kind, filename",
    _load_all_compliance_cases("error"),
)
def test_search_json_compliance_errors(raw_bytes, expression, error_kind, filename):
    with pytest.raises(ValueError):
        jmespath_rs.search_json(expression, raw_bytes)


def test_search_json_str_bytes_and_compiled():
    payload_str = '{"items": [{"id": 1, "ok": true}, {"id": 2, "ok": false}]}'
    payload_bytes = payload_str.encode("utf-8")
    compiled = jmespath_rs.compile("items[?ok].id")
    assert compiled.search_json(payload_bytes) == [1]
    assert compiled.search_json(payload_str) == [1]
    assert jmespath_rs.search_json("items[?ok].id", payload_str) == [1]
    assert jmespath_rs.search_json("items[?ok].id", payload_bytes) == [1]


def test_search_json_invalid_inputs():
    with pytest.raises(exceptions.JMESPathError):
        jmespath_rs.search_json("foo", b"{not valid json")
    with pytest.raises(TypeError):
        jmespath_rs.search_json("foo", {"foo": 1})  # type: ignore[arg-type]


def test_zero_reference_cycles_issue_291():
    """Regression test for jmespath/jmespath.py#291: search() & compile() create 0 ref cycles."""
    data = {
        "reservations": [
            {
                "instances": [
                    {"id": f"i-{i}", "state": "running" if i % 2 == 0 else "stopped", "score": i}
                    for i in range(10)
                ]
            }
        ]
    }
    expr = "reservations[].instances[] | [?state == 'running'] | sort_by(@, &score)[*].{id: id, s: score}"

    # Warm up caches before measuring cycles.
    compiled = jmespath_rs.compile(expr)
    assert len(compiled.search(data)) == 5

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        gc.collect()
        for _ in range(500):
            res1 = jmespath_rs.search(expr, data)
            res2 = compiled.search(data, options=Options(dict_cls=OrderedDict))
            assert len(res1) == 5
            assert len(res2) == 5
        collected = gc.collect()
        assert collected == 0, f"Expected 0 cyclic garbage objects, gc.collect() found {collected}"
    finally:
        if was_enabled:
            gc.enable()


def test_patch_and_unpatch_real_jmespath():
    if not REAL_JMESPATH_MODULES:
        pytest.skip("upstream jmespath package not installed in this environment")

    try:
        sys.modules.update(REAL_JMESPATH_MODULES)
        import jmespath as real_jp  # type: ignore[import-untyped]

        orig_search = real_jp.search
        orig_compile = real_jp.compile
        assert orig_search is not jmespath_rs.search

        assert jmespath_rs.patch() is True
        assert jmespath_rs.patch() is False  # idempotent
        assert real_jp.search is jmespath_rs.search
        assert real_jp.compile is jmespath_rs.compile

        compiled = real_jp.compile("a.b[?x > `1`].x")
        assert isinstance(compiled, ParsedResult)
        assert compiled.search({"a": {"b": [{"x": 1}, {"x": 3}]}}) == [3]

        # Works seamlessly with upstream jmespath.Options(dict_cls=OrderedDict)
        res = real_jp.search(
            "{z: a, a: b}",
            {"a": 1, "b": 2},
            options=real_jp.Options(dict_cls=OrderedDict),
        )
        assert isinstance(res, OrderedDict)
        assert list(res.keys()) == ["z", "a"]

        assert jmespath_rs.unpatch() is True
        assert jmespath_rs.unpatch() is False  # idempotent
        assert real_jp.search is orig_search
        assert real_jp.compile is orig_compile
    finally:
        jmespath_rs.unpatch()
        sys.modules.update(ALIASED_JMESPATH_MODULES)


def test_custom_functions_with_expref_and_dict_cls():
    class MyFunctions(functions.Functions):
        @functions.signature({"types": ["array"]}, {"types": ["expref"]})
        def _func_double_map(self, arr, expref):
            return [expref.visit(expref.expression, item) * 2 for item in arr]

        @functions.signature({"types": ["number"]})
        def _func_triple(self, x):
            return x * 3

    opts = Options(dict_cls=OrderedDict, custom_functions=MyFunctions())
    data = {"nums": [{"v": 2}, {"v": 5}]}
    out = jmespath_rs.search("{d: double_map(nums, &v), t: triple(`4`)}", data, options=opts)
    assert isinstance(out, OrderedDict)
    assert list(out.keys()) == ["d", "t"]
    assert out["d"] == [4, 10]
    assert out["t"] == 12

    # Also works via search_json with custom_functions
    raw = json.dumps(data).encode("utf-8")
    out_json = jmespath_rs.search_json(
        "{d: double_map(nums, &v), t: triple(`4`)}", raw, options=opts
    )
    assert isinstance(out_json, OrderedDict)
    assert out_json == out


def test_python_mapping_sequence_numeric_types():
    proxy = types.MappingProxyType({"a": (10, 20, 30), "b": collections.UserList([1, 2, 3])})
    user_dict = collections.UserDict({"nested": proxy})
    assert jmespath_rs.search("nested.a[1]", user_dict) == 20
    assert jmespath_rs.search("nested.a[::-1]", user_dict) == [30, 20, 10]
    assert jmespath_rs.search("nested.b[?@ > `1`]", user_dict) == [2, 3]
    assert jmespath_rs.search("length(nested.a)", user_dict) == 3
    assert jmespath_rs.search("sum(nested.b)", user_dict) == 6
    assert jmespath_rs.search("type(nested)", user_dict) == "object"
    assert jmespath_rs.search("type(nested.a)", user_dict) == "array"

    big = 10**100
    assert jmespath_rs.search("x == y", {"x": big, "y": big}) is True
    assert jmespath_rs.search("x > `1`", {"x": big}) is True
    assert jmespath_rs.search("sum(@)", [big, 1]) == big + 1
    assert jmespath_rs.search("abs(@)", -big) == big

    d = decimal.Decimal("42.5")
    assert jmespath_rs.search("v >= `42`", {"v": d}) is True
    assert jmespath_rs.search("abs(v)", {"v": -d}) == d

    now = datetime(2026, 12, 6, 12, 0, 0)
    assert json.loads(jmespath_rs.search("to_string(@)", now)) == str(now)


def test_bool_number_and_contains_edge_cases():
    assert jmespath_rs.search("`0` == `false`", {}) is False
    assert jmespath_rs.search("`1` == `true`", {}) is False
    assert jmespath_rs.search("`[0]` == `[false]`", {}) is False
    assert jmespath_rs.search('`{"a": 1}` == `{"a": true}`', {}) is False
    assert jmespath_rs.search("`1` == `1.0`", {}) is True
    assert jmespath_rs.search("! `0`", {}) is False
    assert jmespath_rs.search("`0` || `5`", {}) == 0
    assert jmespath_rs.search("`0` && `5`", {}) == 5
    assert jmespath_rs.search("contains(`[false]`, `0`)", {}) is False
    assert jmespath_rs.search("contains('abc', `1`)", {}) is False
    assert jmespath_rs.search("`1` < 'a'", {}) is None


def test_unicode_and_escapes():
    data = {"😀": "a✓😀b", "cjk_键": ["日本語", "한국어"]}
    assert jmespath_rs.search(r'"\uD83D\uDE00"', data) == "a✓😀b"
    assert jmespath_rs.search(r'length("\uD83D\uDE00")', data) == 4
    assert jmespath_rs.search(r'reverse("\uD83D\uDE00")', data) == "b😀✓a"
    assert jmespath_rs.search('"cjk_键"[0]', data) == "日本語"
    assert jmespath_rs.search(r"'it\'s \\ raw'", {}) == r"it's \\ raw"


def test_multithreaded_compile_search_and_search_json():
    payload = {"items": [{"k": i, "v": f"val-{i}"} for i in range(100)]}
    raw_bytes = json.dumps(payload).encode("utf-8")
    errors = []

    def worker(tid: int):
        try:
            for step in range(80):
                expr = f"items[?k >= `{step % 50}`].v | [0]"
                r1 = jmespath_rs.search(expr, payload)
                r2 = jmespath_rs.search_json(expr, raw_bytes)
                assert r1 == f"val-{step % 50}"
                assert r2 == r1
                if tid == 0 and step == 40:
                    parser.Parser.purge()
        except Exception as exc:  # noqa: BLE001  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_exception_aliases_and_hierarchy():
    assert exceptions.VariadicArityError is exceptions.VariadictArityError
    assert issubclass(exceptions.ParseError, exceptions.JMESPathError)
    assert issubclass(exceptions.JMESPathError, ValueError)
    assert issubclass(exceptions.LexerError, exceptions.ParseError)
    assert issubclass(exceptions.ArityError, exceptions.ParseError)
    with pytest.raises(exceptions.UnknownFunctionError):
        jmespath_rs.search("no_such_func(@)", {})
    with pytest.raises(exceptions.EmptyExpressionError):
        jmespath_rs.compile("")
