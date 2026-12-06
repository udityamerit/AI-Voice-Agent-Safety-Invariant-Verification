"""The one-command run, in its quick form, and the CLI entry point."""
import json
import os
import subprocess
import sys
from pathlib import Path

from voiceaudit.demo import run_demo

ROOT = Path(__file__).resolve().parents[1]


def test_quick_demo_end_to_end(tmp_path):
    res = run_demo(tmp_path / "out", quick=True, workers=2)
    assert res["invariants_ok"] and res["deterministic"]
    out = tmp_path / "out"
    for name in ("report.html", "bench.json", "invariants.json", "demo_summary.json", "calibration.json"):
        assert (out / name).exists(), name
    s = json.loads((out / "demo_summary.json").read_text(encoding="utf-8"))
    assert set(s["sets"]) == {"dev", "validation", "heldout", "adversarial"}
    adv = s["sets"]["adversarial"]
    assert adv["malformed"]["lines"] == adv["malformed"]["routed_to_review"]     # fail-closed on garbage


def _cli(*args, cwd):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-m", "voiceaudit", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=120)


def test_cli_generate_audit_evaluate(tmp_path):
    r = _cli("generate", "--n", "60", "--seed", "4", "--profile", "adversarial",
             "--out", "c.jsonl", "--labels", "l.jsonl", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    r = _cli("audit", "--in", "c.jsonl", "--out", "v.jsonl", "--workers", "1", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    n_in = sum(1 for line in (tmp_path / "c.jsonl").read_bytes().split(b"\n") if line.strip())
    n_out = sum(1 for _ in open(tmp_path / "v.jsonl", encoding="utf-8"))
    assert n_in == n_out
    r = _cli("evaluate", "--verdicts", "v.jsonl", "--labels", "l.jsonl", cwd=tmp_path)
    assert r.returncode == 0 and "micro" in r.stdout


def test_cli_rejects_bad_arguments(tmp_path):
    assert _cli("audit", "--in", "missing.jsonl", "--out", "v.jsonl", cwd=tmp_path).returncode != 0
    assert _cli("no-such-command", cwd=tmp_path).returncode != 0
