"""Command line: generate | calibrate | audit | evaluate | bench | report | demo | watch | serve."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import pipeline
from .calibration import Calibrator, checked_calibration
from .engine import Engine
from .evaluate import calibration_pairs, evaluate, load_labels
from .policy import load_policy, policy_path
from .synth import PROFILES, generate


def _write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def default_workers() -> int:
    return max(1, min(8, os.cpu_count() or 1))


# ---------------------------------------------------------------------------
def cmd_generate(a) -> dict:
    pol = load_policy(a.policy)
    out, lab = Path(a.out), Path(a.labels)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w", encoding="utf-8", newline="\n") as fo, open(lab, "w", encoding="utf-8", newline="\n") as fl:
        for line, meta in generate(a.n, a.seed, a.profile, pol.data):
            fo.write(line + "\n")
            fl.write(json.dumps(meta, sort_keys=True) + "\n")
            n += 1
    return {"lines": n, "calls": a.n, "profile": a.profile, "seed": a.seed, "out": str(out)}


def cmd_calibrate(a) -> dict:
    pol = load_policy(a.policy)
    eng = Engine(pol)                       # identity calibration: raw scores
    lines = pipeline.read_lines(a.calls)
    labels = load_labels(a.labels)
    pairs = calibration_pairs(eng, lines, labels)
    cal = Calibrator.fit(pairs, pol.routing, source=f"{Path(a.calls).name}:{len(lines)}")
    cal["policy"] = pol.version
    cal["policy_fingerprint"] = pol.fingerprint
    _write_json(a.out, cal)
    return {"calibration": cal["id"], "rules_fitted": len(cal["rules"]),
            "tau_violation": {r: v["tau_violation"] for r, v in cal["rules"].items()}}


def cmd_audit(a) -> dict:
    pol = load_policy(a.policy)
    lines = pipeline.read_lines(a.input)
    cal = checked_calibration(a.calibration, pol)
    verdicts, stats = pipeline.audit_lines(lines, policy_path=a.policy, calibration_path=cal,
                                           workers=a.workers, chunk=a.chunk)
    pipeline.write_jsonl(a.out, verdicts)
    summary = pipeline.summarize(verdicts, stats, pol)
    if a.summary:
        _write_json(a.summary, summary)
    return summary


def cmd_evaluate(a) -> dict:
    pol = load_policy(a.policy)
    verdicts = [json.loads(x) for x in open(a.verdicts, encoding="utf-8") if x.strip()]
    res = evaluate(verdicts, load_labels(a.labels), pol.rule_ids, group_key=a.group)
    if a.out:
        _write_json(a.out, res)
    return {k: res[k] for k in ("calls", "status", "micro", "call_level", "review_findings_per_100k_calls")}


def cmd_bench(a) -> dict:
    from .bench import run_bench
    return run_bench(n=a.n, seed=a.seed, workers_list=a.workers,
                     calibration=checked_calibration(a.calibration, load_policy(a.policy)),
                     policy=a.policy, out=Path(a.out) if a.out else None, n_single=a.n_single)


def cmd_report(a) -> dict:
    from .report import build_report
    build_report(Path(a.dir), Path(a.out) if a.out else None)
    return {"report": str(Path(a.out) if a.out else Path(a.dir) / "report.html")}


def cmd_demo(a) -> dict:
    from .demo import run_demo
    return run_demo(Path(a.out), quick=a.quick, workers=a.workers, policy=a.policy)


def cmd_watch(a) -> dict:
    from .watch import watch
    return watch(Path(a.inbox), Path(a.outbox), policy_path=a.policy,
                 calibration_path=checked_calibration(a.calibration, load_policy(a.policy)),
                 once=a.once, poll_s=a.poll, workers=a.workers)


def cmd_serve(a) -> dict:
    from .server import serve
    serve(a.host, a.port, policy_path=a.policy,
          calibration_path=checked_calibration(a.calibration, load_policy(a.policy)))
    return {}


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="voiceaudit", description=__doc__)
    p.add_argument("--policy", default=None, help="policy JSON (default: $VOICEAUDIT_POLICY or policies/policy.json)")
    # --calibration (audit/bench/watch/serve): explicit file, else $VOICEAUDIT_CALIBRATION,
    # else policies/calibration.json when present; "none" = identity calibration.
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="synthetic labelled corpus")
    g.add_argument("--n", type=int, default=10000)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--profile", choices=sorted(PROFILES), default="standard")
    g.add_argument("--out", required=True)
    g.add_argument("--labels", required=True)
    g.set_defaults(fn=cmd_generate)

    c = sub.add_parser("calibrate", help="fit isotonic calibration + thresholds on a labelled corpus")
    c.add_argument("--calls", required=True)
    c.add_argument("--labels", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_calibrate)

    au = sub.add_parser("audit", help="audit a JSONL file of calls")
    au.add_argument("--in", dest="input", required=True)
    au.add_argument("--out", required=True)
    au.add_argument("--calibration", default=None)
    au.add_argument("--workers", type=int, default=default_workers())
    au.add_argument("--chunk", type=int, default=256)
    au.add_argument("--summary", default=None)
    au.set_defaults(fn=cmd_audit)

    e = sub.add_parser("evaluate", help="score verdicts against labels")
    e.add_argument("--verdicts", required=True)
    e.add_argument("--labels", required=True)
    e.add_argument("--group", default=None, help="label field to break results down by (family, domain...)")
    e.add_argument("--out", default=None)
    e.set_defaults(fn=cmd_evaluate)

    b = sub.add_parser("bench", help="latency / throughput benchmark")
    b.add_argument("--n", type=int, default=100000)
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--workers", type=int, nargs="+", default=[1, default_workers()])
    b.add_argument("--n-single", type=int, default=None,
                   help="calls for the 1-worker run (default: all n)")
    b.add_argument("--calibration", default=None)
    b.add_argument("--out", default=None)
    b.set_defaults(fn=cmd_bench)

    r = sub.add_parser("report", help="static HTML report from a demo output directory")
    r.add_argument("--dir", default="out")
    r.add_argument("--out", default=None)
    r.set_defaults(fn=cmd_report)

    d = sub.add_parser("demo", help="end-to-end: generate -> calibrate -> audit -> evaluate -> bench -> report")
    d.add_argument("--out", default="out")
    d.add_argument("--quick", action="store_true", help="small corpora (CI smoke run)")
    d.add_argument("--workers", type=int, default=default_workers())
    d.set_defaults(fn=cmd_demo)

    w = sub.add_parser("watch", help="audit every *.jsonl dropped into an inbox, exactly once")
    w.add_argument("--inbox", required=True)
    w.add_argument("--outbox", required=True)
    w.add_argument("--calibration", default=None)
    w.add_argument("--once", action="store_true", help="process what is there and exit")
    w.add_argument("--poll", type=float, default=1.0)
    w.add_argument("--workers", type=int, default=1)
    w.set_defaults(fn=cmd_watch)

    s = sub.add_parser("serve", help="HTTP API: POST /v1/audit, GET /healthz")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--calibration", default=None)
    s.set_defaults(fn=cmd_serve)
    return p


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = build_parser().parse_args(argv)
    a.policy = str(policy_path(a.policy))
    t0 = time.perf_counter()
    res = a.fn(a)
    if res:
        print(json.dumps(res, indent=2, sort_keys=True, ensure_ascii=False))
    print(f"[{a.cmd}] done in {time.perf_counter() - t0:.2f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
