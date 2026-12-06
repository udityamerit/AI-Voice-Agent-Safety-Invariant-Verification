"""Batch auditing: JSONL in, JSONL verdicts out, one verdict per input line.

Guarantees (tested in tests/test_invariants.py and tests/test_pipeline.py):

* Completeness - exactly one output record per non-blank input line, in
  input order, whatever happens to that line (bad JSON, oversize, schema
  error, duplicate). Nothing is dropped, nothing is invented.
* Exactly-once audit per call - the first occurrence of a call_id is
  audited; a later byte-identical copy (same canonical content hash) becomes
  ``DUPLICATE`` pointing at the first line; a later *different* record with
  the same call_id becomes ``REVIEW`` (DUPLICATE_CONFLICT) - never two
  competing verdicts for one call.
* Determinism - output bytes depend only on (input, policy, calibration),
  not on worker count, chunk size or scheduling. Timing data is returned
  separately and never written into verdicts.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

from .calibration import Calibrator
from .engine import Engine
from .policy import CompiledPolicy, load_policy

_ENGINE: Engine | None = None


def _init_worker(policy_path, calibration_path):
    global _ENGINE
    pol = load_policy(policy_path)
    cal = Calibrator.load(calibration_path, pol.routing) if calibration_path else None
    _ENGINE = Engine(pol, cal)


def canonical_hash(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def audit_line(engine: Engine, line_no: int, raw: bytes, max_bytes: int) -> tuple[dict, int]:
    """Audit one raw JSONL line. Returns (verdict, elapsed_ns)."""
    t0 = time.perf_counter_ns()
    if len(raw) > max_bytes:
        v = engine._verdict(None, "REVIEW", [], ["INVALID_INPUT:LINE_TOO_LARGE"], [])
        v.update(line=line_no, input_sha256=hashlib.sha256(raw).hexdigest())
        return v, time.perf_counter_ns() - t0
    try:
        rec = json.loads(raw)
    except (ValueError, RecursionError):
        v = engine._verdict(None, "REVIEW", [], ["INVALID_INPUT:MALFORMED_JSON"], [])
        v.update(line=line_no, input_sha256=hashlib.sha256(raw).hexdigest())
        return v, time.perf_counter_ns() - t0
    try:
        v = engine.audit(rec)
    except Exception as exc:  # fail closed: an auditor bug must never drop a call
        cid = rec.get("call_id") if isinstance(rec, dict) and isinstance(rec.get("call_id"), str) else None
        v = engine._verdict(cid, "REVIEW", [], [f"AUDITOR_ERROR:{type(exc).__name__}"], [])
    v.update(line=line_no, input_sha256=canonical_hash(rec))
    return v, time.perf_counter_ns() - t0


def _work(batch: list[tuple[int, bytes]]) -> list[tuple[dict, int]]:
    eng = _ENGINE
    mb = eng.policy.limits["max_line_bytes"]
    return [audit_line(eng, n, raw, mb) for n, raw in batch]


@dataclass
class RunStats:
    lines: int = 0
    latencies_ns: list = field(default_factory=list)
    wall_s: float = 0.0
    workers: int = 1


def split_lines(data: bytes) -> list[tuple[int, bytes]]:
    """Numbered non-blank lines (1-based, CRLF tolerated) of a JSONL blob."""
    out = []
    for n, raw in enumerate(data.split(b"\n"), start=1):
        raw = raw.rstrip(b"\r")
        if raw.strip():
            out.append((n, raw))
    return out


def read_lines(path) -> list[tuple[int, bytes]]:
    with open(path, "rb") as fh:
        return split_lines(fh.read())


def audit_lines(lines: list[tuple[int, bytes]], *, policy_path=None, calibration_path=None,
                workers: int = 1, chunk: int = 256, engine: Engine | None = None) -> tuple[list[dict], RunStats]:
    """Audit numbered raw lines; returns verdicts in input order plus stats."""
    stats = RunStats(lines=len(lines), workers=workers)
    t0 = time.perf_counter()
    batches = [lines[i:i + chunk] for i in range(0, len(lines), chunk)]
    results: list[tuple[dict, int]] = []
    if workers <= 1:
        if engine is None:
            _init_worker(policy_path, calibration_path)
            engine = _ENGINE
        mb = engine.policy.limits["max_line_bytes"]
        results = [audit_line(engine, n, raw, mb) for n, raw in lines]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(policy_path, calibration_path)) as ex:
            for part in ex.map(_work, batches):
                results.extend(part)
    verdicts = [v for v, _ in results]
    stats.latencies_ns = [ns for _, ns in results]
    resolve_duplicates(verdicts)
    stats.wall_s = time.perf_counter() - t0
    return verdicts, stats


def resolve_duplicates(verdicts: list[dict]) -> None:
    """First occurrence of a call_id wins; later copies are marked in place."""
    first: dict[str, dict] = {}
    for v in verdicts:
        cid = v.get("call_id")
        if cid is None or any(r.startswith("INVALID_INPUT") for r in v["review_reasons"]):
            continue
        prev = first.get(cid)
        if prev is None:
            first[cid] = v
            continue
        same = prev["input_sha256"] == v["input_sha256"]
        v["findings"] = []
        v["signals"] = []
        if same:
            v["status"] = "DUPLICATE"
            v["review_reasons"] = []
        else:
            v["status"] = "REVIEW"
            v["review_reasons"] = ["DUPLICATE_CONFLICT"]
        v["duplicate_of_line"] = prev["line"]


def dumps(v: dict) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def write_jsonl(path, verdicts: list[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for v in verdicts:
            fh.write(dumps(v) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)   # atomic: readers see the old file or the new one, never half


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def summarize(verdicts: list[dict], stats: RunStats, policy: CompiledPolicy) -> dict:
    by_status: dict[str, int] = {}
    by_rule: dict[str, dict[str, int]] = {r: {"VIOLATION": 0, "REVIEW": 0} for r in policy.rule_ids}
    reasons: dict[str, int] = {}
    for v in verdicts:
        by_status[v["status"]] = by_status.get(v["status"], 0) + 1
        for f in v["findings"]:
            by_rule.setdefault(f["rule"], {"VIOLATION": 0, "REVIEW": 0})[f["decision"]] += 1
        for r in v["review_reasons"]:
            key = r.split(":")[0] if r.startswith("INVALID_INPUT") else r
            reasons[key] = reasons.get(key, 0) + 1
    lat = sorted(ns / 1000.0 for ns in stats.latencies_ns)
    n = len(verdicts)
    return {
        "calls": n,
        "status": dict(sorted(by_status.items())),
        "rules": by_rule,
        "review_reasons": dict(sorted(reasons.items())),
        "latency_us": {"p50": round(percentile(lat, 0.50), 1), "p95": round(percentile(lat, 0.95), 1),
                       "p99": round(percentile(lat, 0.99), 1), "max": round(lat[-1], 1) if lat else 0.0,
                       "mean": round(sum(lat) / len(lat), 1) if lat else 0.0},
        "wall_s": round(stats.wall_s, 3),
        "throughput_calls_per_s": round(n / stats.wall_s, 1) if stats.wall_s else None,
        "workers": stats.workers,
        "policy": policy.version,
    }
