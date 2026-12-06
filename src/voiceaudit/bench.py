"""Latency / throughput benchmark on a synthetic day of calls.

What is measured, and how:

* per-call service time - ``perf_counter_ns`` around parse + validate + all
  rules + calibration + verdict for one line, inside the worker (so it
  excludes queueing); reported as p50 / p95 / p99 / max;
* batch throughput     - wall-clock calls/s for the whole file, including
  process start-up and result collection, for each worker count;
* scaling              - speed-up and parallel efficiency against 1 worker;
* determinism          - the 1-worker and N-worker runs must produce
  byte-identical verdicts for the calls both audited (checked, not assumed).

Corpus: the ``standard`` traffic mix, so the numbers describe a normal
day. Generation time is reported separately and never counted.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

from . import pipeline
from .policy import load_policy
from .synth import generate

HIST_EDGES_US = [100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 10000, 20000, 50000]


def _total_ram_gb() -> float | None:
    try:
        if sys.platform == "win32":
            class MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MemStatus()
            st.dwLength = ctypes.sizeof(MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return round(st.ullTotalPhys / 2**30, 1)
            return None
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 2**20, 1)
    except (OSError, AttributeError, ValueError):
        return None
    return None


def _cpu_model() -> str:
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": _total_ram_gb(),
        "in_container": Path("/.dockerenv").exists(),
    }


def histogram(lat_us: list[float]) -> list[dict]:
    edges = [0] + HIST_EDGES_US + [float("inf")]
    out = []
    for lo, hi in zip(edges, edges[1:]):
        n = sum(1 for x in lat_us if lo <= x < hi)
        out.append({"lo_us": lo, "hi_us": None if hi == float("inf") else hi, "n": n})
    return out


def _digest(verdicts: list[dict]) -> str:
    h = hashlib.sha256()
    for v in verdicts:
        h.update(pipeline.dumps(v).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def run_bench(n: int = 100000, seed: int = 7, workers_list=(1,), calibration=None, policy=None,
              out: Path | None = None, n_single: int | None = None) -> dict:
    pol = load_policy(policy)
    t0 = time.perf_counter()
    lines, n_bytes = [], 0
    for i, (line, _meta) in enumerate(generate(n, seed, "standard", pol.data), start=1):
        raw = line.encode("utf-8")
        n_bytes += len(raw)
        lines.append((i, raw))
    gen_s = time.perf_counter() - t0

    runs = []
    sizes = [len(lines) if (w > 1 or not n_single) else min(n_single, len(lines)) for w in workers_list]
    common = min(sizes) if sizes else 0
    digests = set()
    base_tput = None
    for w, size in zip(workers_list, sizes):
        subset = lines[:size]
        verdicts, stats = pipeline.audit_lines(subset, policy_path=policy, calibration_path=calibration,
                                               workers=w, chunk=256)
        lat = sorted(ns / 1000.0 for ns in stats.latencies_ns)
        tput = len(subset) / stats.wall_s
        if w == 1:
            base_tput = tput
        runs.append({
            "workers": w,
            "calls": len(subset),
            "wall_s": round(stats.wall_s, 3),
            "throughput_calls_per_s": round(tput, 1),
            "latency_us": {q: round(pipeline.percentile(lat, p), 1)
                           for q, p in (("p50", .5), ("p95", .95), ("p99", .99))}
                          | {"max": round(lat[-1], 1), "mean": round(sum(lat) / len(lat), 1)},
            "histogram": histogram(lat),
            "seconds_for_100k_calls": round(100000 / tput, 1),
        })
        # verdict k depends only on lines <= k, so prefixes are comparable
        digests.add(_digest(verdicts[:common]))
    if base_tput:
        for r in runs:
            r["speedup_vs_1"] = round(r["throughput_calls_per_s"] / base_tput, 2)
            r["parallel_efficiency"] = round(r["speedup_vs_1"] / r["workers"], 2)

    res = {
        "corpus": {"profile": "standard", "calls": n, "seed": seed, "bytes": n_bytes,
                   "mean_bytes_per_call": round(n_bytes / max(n, 1)), "generate_s": round(gen_s, 2)},
        "runs": runs,
        "deterministic_across_workers": len(digests) <= 1,
        "determinism_checked_calls": common,
        "calibration": str(calibration) if calibration else "identity",
        "policy": pol.version,
        "environment": environment(),
    }
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, out)
    return res

