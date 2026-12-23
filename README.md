# jmespath-rs

[![PyPI version](https://img.shields.io/pypi/v/jmespath-rs.svg)](https://pypi.org/project/jmespath-rs/)
[![PyPI downloads/month](https://img.shields.io/pypi/dm/jmespath-rs.svg)](https://pypistats.org/packages/jmespath-rs)
[![Total downloads](https://static.pepy.tech/badge/jmespath-rs)](https://pepy.tech/projects/jmespath-rs)
[![CI](https://github.com/brixtonpham/jmespath-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/brixtonpham/jmespath-rs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Fast, memory-safe (`#![forbid(unsafe_code)]`), drop-in Rust replacement for Python's [`jmespath`](https://github.com/jmespath/jmespath.py).

- **100% specification compatible** — passes the complete upstream `jmespath.py` test suite and all official JMESPath compliance tests (991 upstream tests + 911 `search_json` compliance cases).
- **Direct PyO3 object traversal** — evaluates compiled Rust ASTs directly against Python `dict`, `list`, `tuple`, `Mapping`, and `Sequence` objects with **zero JSON re-serialization**.
- **Zero reference cycles** — eliminates the per-call cyclic garbage leak in `jmespath.py` (`gc.collect() == 0` after thousands of queries).
- **GIL-free raw JSON search (`search_json`)** — parses UTF-8 JSON bytes into a zero-copy borrowed DOM and evaluates the query in Rust with the GIL released, converting only the matched result into Python objects (up to **9× lower Python heap peak**).
- **One-line runtime patching** — `jmespath_rs.patch()` accelerates existing `boto3`, `botocore`, and `ansible` code without changing imports.
- **Full `Options` parity** — supports `Options(dict_cls=OrderedDict, custom_functions=...)` and all 26 built-in JMESPath functions.
- **Prebuilt `abi3-py39` wheels** — single stable-ABI wheel for Python 3.9–3.14 across Linux, macOS, and Windows.

## Installation

```bash
pip install jmespath-rs
```

## Usage

### Drop-in replacement

```python
import jmespath_rs as jmespath

data = {
    "Reservations": [
        {
            "Instances": [
                {"InstanceId": "i-01", "State": {"Name": "running"}},
                {"InstanceId": "i-02", "State": {"Name": "stopped"}},
            ]
        }
    ]
}

ids = jmespath.search(
    "Reservations[].Instances[?State.Name == 'running'][].InstanceId",
    data,
)
# ['i-01']

expr = jmespath.compile("Reservations[].Instances[].InstanceId")
all_ids = expr.search(data)
```

### One-line `boto3` / `botocore` patch

```python
import jmespath_rs

jmespath_rs.patch()
# All subsequent jmespath.search() and jmespath.compile() calls run in Rust.

# Restore upstream jmespath at any time:
jmespath_rs.unpatch()
```

### Fast raw JSON search (GIL released)

When querying raw HTTP/API JSON payloads, skip `json.loads()` completely:

```python
import jmespath_rs

raw_bytes = b'{"items": [{"name": "a", "active": true}, {"name": "b", "active": false}]}'
names = jmespath_rs.search_json("items[?active].name", raw_bytes)
# ['a']

# Precompiled expressions also support search_json():
compiled = jmespath_rs.compile("items[?active].name")
names = compiled.search_json(raw_bytes)
```

### Custom functions and `dict_cls`

```python
from collections import OrderedDict
import jmespath_rs
from jmespath_rs import Options, functions


class CustomFunctions(functions.Functions):
    @functions.signature({"types": ["number"]}, {"types": ["number"]})
    def _func_add(self, x, y):
        return x + y


opts = Options(dict_cls=OrderedDict, custom_functions=CustomFunctions())
result = jmespath_rs.search("{sum: add(`2`, `3`), ok: `true`}", {}, options=opts)
# OrderedDict([('sum', 5), ('ok', True)])
```

## Benchmarks

Measured locally on Apple Silicon (CPython 3.12, `jmespath==1.1.0` vs `jmespath-rs==0.1.0`) using [`benchmarks/bench.py`](benchmarks/bench.py):

### In-memory Python object queries

| Workload | `jmespath.search` | `jmespath_rs.search` | Speedup | `compile().search` speedup |
|---|---:|---:|---:|---:|
| AWS EC2 `describe-instances` (600 instances) | 2,896 µs | 420 µs | **6.9×** | **6.4×** |
| AWS S3 `list-objects` (1,000 objects) | 3,120 µs | 315 µs | **9.9×** | **10.2×** |
| AWS IAM policies (300 × 4 statements) | 434 µs | 30.4 µs | **14.3×** | **15.5×** |
| Kubernetes `PodList` (500 pods) | 2,568 µs | 212 µs | **12.1×** | **7.9×** |
| Small API payload (hot lookup) | 5.6 µs | 0.7 µs | **8.3×** | **9.1×** |

### Raw JSON bytes (`json.loads` + `jmespath` vs `jmespath_rs.search_json`)

| Workload | Payload size | `json.loads` + `jmespath` | `jmespath_rs.search_json` | Speedup |
|---|---:|---:|---:|---:|
| AWS EC2 `describe-instances` (600) | 226.9 KiB | 3,375 µs | 936 µs | **3.6×** |
| AWS S3 `list-objects` (1,000) | 181.5 KiB | 3,243 µs | 463 µs | **7.0×** |
| AWS IAM policies (300 × 4) | 202.7 KiB | 1,839 µs | 626 µs | **2.9×** |
| Kubernetes `PodList` (500 pods) | 145.7 KiB | 3,157 µs | 773 µs | **4.1×** |
| Small API payload | 0.1 KiB | 6.6 µs | 0.9 µs | **7.4×** |

### Python heap peak (`tracemalloc`) & cyclic garbage (`gc.collect()`)

| Benchmark | `jmespath` 1.1.0 | `jmespath_rs` 0.1.0 | Improvement |
|---|---:|---:|---:|
| EC2 in-memory (50 runs) — peak heap | 167.4 KiB | 56.1 KiB | **3.0× lower** |
| EC2 in-memory (50 runs) — cyclic GC objects | 950 | **0** | **0 cycles** |
| EC2 raw JSON E2E (20 runs) — peak heap | 1,386.6 KiB | 153.1 KiB | **9.1× lower** |
| EC2 raw JSON E2E (20 runs) — cyclic GC objects | 380 | **0** | **0 cycles** |

## Development

```bash
# Format, lint, and test Rust core
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test

# Build release extension and run full Python test suite (upstream + dedicated)
maturin develop --release
pytest
ruff check python tests benchmarks
```

## License

MIT — see [LICENSE](LICENSE).
