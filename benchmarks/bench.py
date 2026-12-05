"""Benchmark suite comparing `jmespath` (1.1.0) vs `jmespath_rs`.

Measures both wall-clock latency and Python heap allocations (`tracemalloc` + cyclic `gc`)
across realistic AWS EC2, S3, IAM, Kubernetes, and small-object API workloads.
"""

from __future__ import annotations

import gc
import json
import statistics
import time
import tracemalloc
from typing import Any, Callable

import jmespath  # type: ignore[import-untyped]
import jmespath_rs


def make_ec2_payload(num_reservations: int = 200, per_res: int = 3) -> dict[str, Any]:
    states = ["running", "stopped", "running", "terminated", "running"]
    itypes = ["c7g.2xlarge", "m7i.xlarge", "r7g.4xlarge", "t4g.medium"]
    azs = ["us-east-1a", "us-east-1b", "us-east-1c"]
    reservations = []
    idx = 0
    for r in range(num_reservations):
        instances = []
        for _ in range(per_res):
            idx += 1
            instances.append(
                {
                    "InstanceId": f"i-{idx:017x}",
                    "InstanceType": itypes[idx % len(itypes)],
                    "State": {"Code": 16 if states[idx % len(states)] == "running" else 80, "Name": states[idx % len(states)]},
                    "Placement": {"AvailabilityZone": azs[idx % len(azs)]},
                    "PrivateIpAddress": f"10.0.{(idx // 250) % 255}.{idx % 250}",
                    "LaunchTime": f"2026-11-{(idx % 28) + 1:02d}T{(idx % 24):02d}:00:00Z",
                    "CpuOptions": {"CoreCount": 4 * ((idx % 4) + 1), "ThreadsPerCore": 2},
                    "Tags": [
                        {"Key": "Name", "Value": f"worker-{idx}"},
                        {"Key": "Env", "Value": "prod" if idx % 3 != 0 else "staging"},
                    ],
                }
            )
        reservations.append({"ReservationId": f"r-{r:012x}", "Instances": instances})
    return {"Reservations": reservations}


def make_s3_payload(num_objects: int = 1000) -> dict[str, Any]:
    exts = [".parquet", ".json", ".csv", ".parquet", ".gz"]
    contents = [
        {
            "Key": f"data/year=2026/month={(i % 12) + 1:02d}/part-{i:05d}{exts[i % len(exts)]}",
            "LastModified": f"2026-12-{(i % 28) + 1:02d}T12:00:00Z",
            "ETag": f'"{i:032x}"',
            "Size": (i * 131_071) % 20_000_000,
            "StorageClass": "STANDARD" if i % 4 != 0 else "GLACIER",
        }
        for i in range(num_objects)
    ]
    return {"Name": "analytics-lake", "IsTruncated": False, "KeyCount": num_objects, "Contents": contents}


def make_iam_payload(num_policies: int = 300) -> dict[str, Any]:
    policies = []
    for i in range(num_policies):
        statements = [
            {
                "Sid": f"Stmt{i}_{j}",
                "Effect": "Allow" if (i + j) % 3 != 0 else "Deny",
                "Action": ["s3:GetObject", "s3:ListBucket"] if j % 2 == 0 else ["ec2:DescribeInstances"],
                "Resource": f"arn:aws:s3:::bucket-{i}/*",
            }
            for j in range(4)
        ]
        policies.append(
            {
                "PolicyName": f"policy-{i}",
                "Arn": f"arn:aws:iam::123456789012:policy/policy-{i}",
                "AttachmentCount": i % 7,
                "PolicyVersionList": [{"VersionId": "v1", "IsDefaultVersion": True, "Document": {"Statement": statements}}],
            }
        )
    return {"Policies": policies}


def make_k8s_payload(num_pods: int = 500) -> dict[str, Any]:
    phases = ["Running", "Running", "Pending", "Running", "CrashLoopBackOff"]
    namespaces = ["default", "payments", "search", "ml-serving", "kube-system"]
    items = []
    for i in range(num_pods):
        phase = phases[i % len(phases)]
        items.append(
            {
                "metadata": {
                    "name": f"svc-{i % 40}-{i:04d}",
                    "namespace": namespaces[i % len(namespaces)],
                    "labels": {"app": f"svc-{i % 40}", "tier": "backend" if i % 2 == 0 else "edge"},
                },
                "status": {
                    "phase": phase,
                    "podIP": f"172.16.{(i // 250) % 255}.{i % 250}",
                    "containerStatuses": [
                        {"name": "app", "ready": phase == "Running", "restartCount": (i * 7) % 12},
                        {"name": "sidecar", "ready": True, "restartCount": i % 3},
                    ],
                },
            }
        )
    return {"apiVersion": "v1", "kind": "PodList", "items": items}


WORKLOADS: list[tuple[str, str, Callable[[], dict[str, Any]], int]] = [
    (
        "AWS EC2 describe-instances (600)",
        "Reservations[].Instances[] | [?State.Name == 'running' && CpuOptions.CoreCount >= `8`] | sort_by(@, &LaunchTime)[*].{id: InstanceId, type: InstanceType, az: Placement.AvailabilityZone, ip: PrivateIpAddress}",
        make_ec2_payload,
        150,
    ),
    (
        "AWS S3 list-objects (1000)",
        "Contents[?Size > `5000000` && ends_with(Key, '.parquet')].{key: Key, size: Size} | sort_by(@, &size)[-10:]",
        make_s3_payload,
        150,
    ),
    (
        "AWS IAM policies (300x4 stmts)",
        "Policies[?AttachmentCount > `2`].PolicyVersionList[?IsDefaultVersion].Document.Statement[][] | [?Effect == 'Allow'].Resource",
        make_iam_payload,
        150,
    ),
    (
        "K8s PodList (500 pods)",
        "items[?status.phase != 'Running' || status.containerStatuses[0].restartCount >= `8`].{ns: metadata.namespace, name: metadata.name, phase: status.phase, restarts: status.containerStatuses[0].restartCount}",
        make_k8s_payload,
        150,
    ),
    (
        "Small API payload (hot lookup)",
        "user.profile.roles[?active].name | [0]",
        lambda: {
            "user": {
                "id": 42,
                "profile": {
                    "name": "Alice",
                    "roles": [
                        {"name": "viewer", "active": False},
                        {"name": "admin", "active": True},
                    ],
                },
            }
        },
        10_000,
    ),
]


def bench_us(fn: Callable[[], Any], iterations: int, rounds: int = 5) -> float:
    fn()  # warm up
    samples = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(iterations):
            fn()
        dt = time.perf_counter() - t0
        samples.append((dt / iterations) * 1e6)
    return statistics.median(samples)


def measure_heap_and_gc(fn: Callable[[], Any], iterations: int) -> tuple[int, int]:
    fn()  # warm up
    gc.collect()
    gc.disable()
    try:
        tracemalloc.start()
        for _ in range(iterations):
            fn()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        cyclic_garbage = gc.collect()
        return peak, cyclic_garbage
    finally:
        gc.enable()


def main() -> None:
    print(f"jmespath {jmespath.__version__} vs jmespath_rs {jmespath_rs.__version__}\n")

    print("### 1. In-memory Python object query (`search` & `compile().search`)\n")
    print(
        f"{'Workload':<34} | {'jmespath':>10} | {'rs.search':>10} | {'Speedup':>8} | {'jp.compile':>10} | {'rs.compile':>10} | {'Speedup':>8}"
    )
    print("-" * 108)

    for name, expr, builder, iters in WORKLOADS:
        data = builder()
        jp_compiled = jmespath.compile(expr)
        rs_compiled = jmespath_rs.compile(expr)
        expected = jp_compiled.search(data)
        assert rs_compiled.search(data) == expected, f"Mismatch on {name}"

        t_jp = bench_us(lambda e=expr, d=data: jmespath.search(e, d), iters)
        t_rs = bench_us(lambda e=expr, d=data: jmespath_rs.search(e, d), iters)
        t_jp_c = bench_us(lambda c=jp_compiled, d=data: c.search(d), iters)
        t_rs_c = bench_us(lambda c=rs_compiled, d=data: c.search(d), iters)
        print(
            f"{name:<34} | {t_jp:8.1f}us | {t_rs:8.1f}us | {t_jp / t_rs:7.1f}x | {t_jp_c:8.1f}us | {t_rs_c:8.1f}us | {t_jp_c / t_rs_c:7.1f}x"
        )

    print("\n### 2. End-to-end raw JSON bytes (`json.loads + jmespath` vs `jmespath_rs.search_json`)\n")
    print(
        f"{'Workload':<34} | {'JSON KB':>8} | {'json+jp':>10} | {'search_json':>11} | {'Speedup':>8}"
    )
    print("-" * 84)

    for name, expr, builder, iters in WORKLOADS:
        data = builder()
        raw = json.dumps(data).encode("utf-8")
        jp_compiled = jmespath.compile(expr)
        rs_compiled = jmespath_rs.compile(expr)
        expected = jp_compiled.search(data)
        assert rs_compiled.search_json(raw) == expected, f"search_json mismatch on {name}"

        e2e_iters = max(20, iters // 3)
        t_py_e2e = bench_us(lambda c=jp_compiled, r=raw: c.search(json.loads(r)), e2e_iters)
        t_rs_json = bench_us(lambda c=rs_compiled, r=raw: c.search_json(r), e2e_iters)
        print(
            f"{name:<34} | {len(raw) / 1024:7.1f}K | {t_py_e2e:8.1f}us | {t_rs_json:9.1f}us | {t_py_e2e / t_rs_json:7.1f}x"
        )

    print("\n### 3. Python heap peak (`tracemalloc`) & cyclic garbage (`gc.collect()`)\n")
    ec2_data = make_ec2_payload()
    ec2_raw = json.dumps(ec2_data).encode("utf-8")
    ec2_expr = WORKLOADS[0][1]

    jp_peak, jp_gc = measure_heap_and_gc(lambda: jmespath.search(ec2_expr, ec2_data), 50)
    rs_peak, rs_gc = measure_heap_and_gc(lambda: jmespath_rs.search(ec2_expr, ec2_data), 50)
    py_e2e_peak, py_e2e_gc = measure_heap_and_gc(
        lambda: jmespath.search(ec2_expr, json.loads(ec2_raw)), 20
    )
    rs_json_peak, rs_json_gc = measure_heap_and_gc(
        lambda: jmespath_rs.search_json(ec2_expr, ec2_raw), 20
    )

    print("EC2 in-memory (50 runs):")
    print(f"  jmespath.search:       peak={jp_peak / 1024:7.1f} KiB, cyclic_gc={jp_gc}")
    print(f"  jmespath_rs.search:    peak={rs_peak / 1024:7.1f} KiB, cyclic_gc={rs_gc} ({jp_peak / max(rs_peak, 1):.1f}x lower peak)")
    print(f"EC2 raw JSON E2E (20 runs, {len(ec2_raw) / 1024:.1f} KiB JSON):")
    print(f"  json.loads + jmespath: peak={py_e2e_peak / 1024:7.1f} KiB, cyclic_gc={py_e2e_gc}")
    print(f"  jmespath_rs.search_json: peak={rs_json_peak / 1024:7.1f} KiB, cyclic_gc={rs_json_gc} ({py_e2e_peak / max(rs_json_peak, 1):.1f}x lower peak)")


if __name__ == "__main__":
    main()
