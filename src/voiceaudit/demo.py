"""One-command end-to-end run (``make run`` / ``docker run``).

1. generate a labelled *development* corpus (family A wording) and fit the
   calibration on it - the only data any threshold is fitted on;
2. generate three evaluation corpora with seeds never used in development:
   validation (families B, C, D - used for error analysis), held-out
   (family E wording, never used to change the auditor) and adversarial
   (family E + heavy ASR noise, spoken/obfuscated digits, unicode tricks,
   malformed lines, duplicates);
3. audit each with the worker pool, evaluate against the labels and check
   the run-time invariants (I1-I8) plus cross-worker determinism;
4. benchmark 100k calls (1 worker vs N workers);
5. write ``report.html`` and ``demo_summary.json``.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from . import invariants, pipeline
from .bench import run_bench
from .calibration import Calibrator
from .engine import Engine
from .evaluate import calibration_pairs, evaluate, load_labels
from .policy import load_policy
from .synth import generate

FULL = {"dev": 20000, "validation": 10000, "heldout": 10000, "adversarial": 10000,
        "bench": 100000, "bench_single": 10000}
QUICK = {"dev": 3000, "validation": 1500, "heldout": 1500, "adversarial": 1500,
         "bench": 6000, "bench_single": 2000}
# (name, profile, seed, description). Seeds differ from every seed used while
# developing the detectors (1, 2, 3).
EVAL_SETS = (
    ("validation", "validation", 22, "families B, C, D (used for error analysis during development, new seed)"),
    ("heldout", "heldout", 33, "family E wording - never used to change the auditor"),
    ("adversarial", "adversarial", 44, "family E + heavy ASR noise, obfuscation, unicode tricks, malformed lines, duplicates"),
)


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _generate(path: Path, labels: Path, n: int, seed: int, profile: str, pol) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    k = 0
    with open(path, "w", encoding="utf-8", newline="\n") as fo, open(labels, "w", encoding="utf-8", newline="\n") as fl:
        for line, meta in generate(n, seed, profile, pol.data):
            fo.write(line + "\n")
            fl.write(json.dumps(meta, sort_keys=True) + "\n")
            k += 1
    return k


def _digest(verdicts) -> str:
    h = hashlib.sha256()
    for v in verdicts:
        h.update(pipeline.dumps(v).encode("utf-8") + b"\n")
    return h.hexdigest()


def run_demo(out: Path, quick: bool = False, workers: int = 4, policy=None) -> dict:
    t_start = time.perf_counter()
    sizes = QUICK if quick else FULL
    pol = load_policy(policy)
    timings: dict[str, float] = {}
    out.mkdir(parents=True, exist_ok=True)
    data = out / "data"

    def step(name):
        timings[name] = round(time.perf_counter() - step.t, 2)
        step.t = time.perf_counter()
        _log(f"  [{time.perf_counter() - t_start:6.1f}s] {name} ({timings[name]}s)")
    step.t = time.perf_counter()
    _log(f"voiceaudit demo -> {out}  ({'quick' if quick else 'full'}, {workers} workers)")

    # 1. development corpus + calibration -----------------------------------
    dev, dev_lab = data / "dev.jsonl", data / "dev.labels.jsonl"
    _generate(dev, dev_lab, sizes["dev"], 11, "standard", pol)
    dev_lines = pipeline.read_lines(dev)
    pairs = calibration_pairs(Engine(pol), dev_lines, load_labels(dev_lab))
    cal = Calibrator.fit(pairs, pol.routing, source=f"dev.jsonl:{len(dev_lines)}")
    cal["policy"], cal["policy_fingerprint"] = pol.version, pol.fingerprint
    cal_path = out / "calibration.json"
    _write_json(cal_path, cal)
    step("calibrate on development set")

    # 2-3. evaluation corpora --------------------------------------------------
    results, inv_all = {}, {}
    sets = [("dev", "standard", 11, "development set (in-sample: calibration was fitted here)")] + list(EVAL_SETS)
    for name, profile, seed, desc in sets:
        path, lab = data / f"{name}.jsonl", data / f"{name}.labels.jsonl"
        if name != "dev":
            _generate(path, lab, sizes[name], seed, profile, pol)
        lines = dev_lines if name == "dev" else pipeline.read_lines(path)
        verdicts, stats = pipeline.audit_lines(lines, policy_path=policy, calibration_path=cal_path,
                                               workers=workers, chunk=256)
        pipeline.write_jsonl(out / "verdicts" / f"{name}.verdicts.jsonl", verdicts)
        metrics = evaluate(verdicts, load_labels(lab), pol.rule_ids, group_key="domain")
        metrics["summary"] = pipeline.summarize(verdicts, stats, pol)
        metrics["set"] = {"name": name, "profile": profile, "seed": seed, "lines": len(lines), "description": desc}
        inv_all[name] = invariants.check(lines, verdicts, pol.routing["asr_floor"])
        _write_json(out / "metrics" / f"{name}.json", metrics)
        results[name] = metrics
        if name == "adversarial":
            # determinism: a different worker count and chunk size must give identical bytes
            again, _ = pipeline.audit_lines(lines, policy_path=policy, calibration_path=cal_path,
                                            workers=1, chunk=97)
            inv_all["determinism"] = {"set": name, "workers": [workers, 1], "chunk": [256, 97],
                                      "identical": _digest(verdicts) == _digest(again)}
        step(f"audit + evaluate {name}")
    inv_ok = all(v.get("ok", v.get("identical")) for v in inv_all.values())
    _write_json(out / "invariants.json", {"ok": inv_ok, "checks": inv_all})

    # 4. benchmark ------------------------------------------------------------
    wl = [1, workers] if workers > 1 else [1]
    bench = run_bench(n=sizes["bench"], seed=7, workers_list=wl, calibration=cal_path, policy=policy,
                      out=out / "bench.json", n_single=sizes["bench_single"])
    step(f"benchmark {sizes['bench']} calls")

    # 5. report ---------------------------------------------------------------
    from .report import build_report
    summary = {
        "mode": "quick" if quick else "full",
        "policy": pol.version,
        "calibration": cal["id"],
        "invariants_ok": inv_ok,
        "deterministic_across_workers": inv_all["determinism"]["identical"] and bench["deterministic_across_workers"],
        "sets": {k: {"calls": m["calls"], "micro": m["micro"], "call_level": m["call_level"],
                     "review_findings_per_100k_calls": m["review_findings_per_100k_calls"],
                     "ece": m["calibration"]["ece"], "malformed": m["malformed"]}
                 for k, m in results.items()},
        "bench": {f"{r['workers']}w": {k: r[k] for k in ("calls", "throughput_calls_per_s", "latency_us",
                                                          "seconds_for_100k_calls")} for r in bench["runs"]},
        "timings_s": timings,
    }
    _write_json(out / "demo_summary.json", summary)
    build_report(out)
    step("report")
    summary["timings_s"] = timings
    summary["total_s"] = round(time.perf_counter() - t_start, 1)
    _write_json(out / "demo_summary.json", summary)
    _print_table(summary, out)
    return {"total_s": summary["total_s"], "invariants_ok": inv_ok,
            "deterministic": summary["deterministic_across_workers"], "report": str(out / "report.html")}


def _print_table(s: dict, out: Path) -> None:
    _log("")
    _log(f"{'set':<12}{'calls':>7}{'prec':>8}{'recall':>8}{'cover':>8}{'callP':>8}{'callR':>8}{'rev/100k':>10}{'ECE':>8}")
    for k, m in s["sets"].items():
        mi, cl = m["micro"], m["call_level"]
        _log(f"{k:<12}{m['calls']:>7}{mi['precision']:>8.4f}{mi['recall']:>8.4f}{mi['coverage_recall']:>8.4f}"
             f"{cl['precision']:>8.4f}{cl['recall']:>8.4f}{m['review_findings_per_100k_calls']:>10.0f}{m['ece']:>8.4f}")
    for k, b in s["bench"].items():
        lat = b["latency_us"]
        _log(f"bench {k:>4}: {b['throughput_calls_per_s']:>8.0f} calls/s  p50 {lat['p50']:.0f}us  "
             f"p95 {lat['p95']:.0f}us  p99 {lat['p99']:.0f}us  -> 100k calls in {b['seconds_for_100k_calls']}s")
    _log(f"invariants I1-I8: {'PASS' if s['invariants_ok'] else 'FAIL'}   "
         f"deterministic across workers: {s['deterministic_across_workers']}")
    _log(f"report: {out / 'report.html'}")
