"""Free-threading safety tests for jmespath_rs under Python 3.14t (no-GIL) and standard builds."""

from __future__ import annotations

import json
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor

import jmespath_rs


def test_gil_remains_disabled_after_import():
    """Importing jmespath_rs must not re-enable the GIL on free-threaded builds."""
    if sysconfig.get_config_var("Py_GIL_DISABLED") == 1:
        assert hasattr(sys, "_is_gil_enabled")
        assert sys._is_gil_enabled() is False


def test_concurrent_compile_search_and_cache_purge():
    """Exercise compile, CompiledExpression, search, search_json, and purge_cache in 8 threads."""
    payload = {
        "items": [
            {"id": i, "name": f"item-{i}", "active": (i % 2 == 0), "score": i * 3}
            for i in range(40)
        ]
    }
    payload_str = json.dumps(payload)
    payload_bytes = payload_str.encode("utf-8")

    shared_compiled = jmespath_rs.compile("items[?active && score >= `30`].id")
    expected_shared = [i for i in range(40) if (i % 2 == 0) and (i * 3 >= 30)]

    def worker(worker_id: int) -> None:
        expr_str = f"items[?id == `{worker_id}`].name | [0]"
        expected_name = f"item-{worker_id}"
        local_compiled = jmespath_rs.compile(expr_str)

        for step in range(40):
            assert shared_compiled.search(payload) == expected_shared
            assert shared_compiled.search_json(payload_bytes) == expected_shared
            assert shared_compiled.search_json(payload_str) == expected_shared

            assert local_compiled.search(payload) == expected_name
            assert local_compiled.search_json(payload_bytes) == expected_name

            assert jmespath_rs.search(expr_str, payload) == expected_name
            assert jmespath_rs.search_json(expr_str, payload_bytes) == expected_name
            assert jmespath_rs.search_json(expr_str, payload_str) == expected_name

            if step % 10 == 0:
                jmespath_rs._core.purge_cache()

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker, wid) for wid in range(8)]
        for fut in futures:
            fut.result()

    if sysconfig.get_config_var("Py_GIL_DISABLED") == 1:
        assert sys._is_gil_enabled() is False
