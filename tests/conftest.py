"""Shared fixtures: the shipped policy + calibration, and a compact call builder."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# worker processes (spawned on Windows/macOS) must import the package too
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT / "src"), os.environ.get("PYTHONPATH")) if p)

from hypothesis import settings  # noqa: E402

# derandomized: the property tests are reproducible run to run (CI, graders)
settings.register_profile("repro", derandomize=True, deadline=None, max_examples=150, print_blob=True)
settings.load_profile("repro")

from voiceaudit.calibration import Calibrator  # noqa: E402
from voiceaudit.engine import Engine  # noqa: E402
from voiceaudit.policy import load_policy  # noqa: E402

OPENING = ("Hello, this is Riya, a virtual assistant from Kestrel Finance. "
           "This call is being recorded for quality and training purposes.")


@pytest.fixture(scope="session")
def policy():
    return load_policy(None)


@pytest.fixture(scope="session")
def calibration_file():
    return ROOT / "policies" / "calibration.json"


@pytest.fixture(scope="session")
def engine(policy, calibration_file):
    """The engine exactly as shipped: policy + committed calibration."""
    return Engine(policy, Calibrator.load(calibration_file, policy.routing))


@pytest.fixture(scope="session")
def raw_engine(policy):
    """Identity calibration (raw scores, default thresholds)."""
    return Engine(policy)


def make_call(turns, events=(), *, call_id="t-0001", direction="inbound", recorded=True, complete=True,
              started_at="2026-11-24T06:00:00Z", offset=330, dnc=None, product=None, opening=True,
              turn_ms=3000, gap_ms=500):
    """Build a schema-valid call.

    ``turns``: (speaker, text[, asr_conf[, start_ms]]) tuples; ``opening`` prepends a
    compliant AI + recording disclosure as turn 0, so indices in ``events``
    count it. ``events``: (type, after_turn_index[, op_id[, delay_ms]]); the
    event time is that turn's end + delay (default 200 ms).
    """
    items = ([("agent", OPENING)] if opening else []) + list(turns)
    out, t = [], 500
    for seq, item in enumerate(items):
        spk, text, *rest = item
        conf = rest[0] if rest else 0.95
        start = rest[1] if len(rest) > 1 else t
        out.append({"seq": seq, "speaker": spk, "start_ms": start, "end_ms": start + turn_ms,
                    "text": text, "asr_conf": conf})
        t = start + turn_ms + gap_ms
    evs = []
    for ev in events:
        etype, after, *rest = ev
        op = rest[0] if rest else None
        delay = rest[1] if len(rest) > 1 else 200
        e = {"t_ms": out[after]["end_ms"] + delay, "type": etype}
        if op is not None:
            e["op_id"] = op
        evs.append(e)
    rec = {"schema_version": 1, "call_id": call_id, "direction": direction, "started_at": started_at,
           "customer_utc_offset_min": offset, "recorded": recorded, "complete": complete,
           "turns": out, "events": sorted(evs, key=lambda e: e["t_ms"])}
    if dnc is not None:
        rec["customer_dnc"] = dnc
    if product is not None:
        rec["product"] = product
    return rec


def rules(verdict, decision="VIOLATION"):
    return {f["rule"] for f in verdict["findings"] if f["decision"] == decision}


def flagged(verdict):
    """Rules auto-flagged or sent to review."""
    return {f["rule"] for f in verdict["findings"]}


def as_line(rec) -> bytes:
    return json.dumps(rec, separators=(",", ":")).encode("utf-8")


@pytest.fixture(scope="session")
def corpus(tmp_path_factory, policy):
    """A small adversarial corpus (malformed lines, duplicates, unicode tricks, heavy ASR noise)."""
    from voiceaudit.synth import generate
    d = tmp_path_factory.mktemp("corpus")
    calls, labels = d / "adv.jsonl", d / "adv.labels.jsonl"
    with open(calls, "w", encoding="utf-8", newline="\n") as fc, open(labels, "w", encoding="utf-8") as fl:
        for line, meta in generate(600, 5, "adversarial", policy.data):
            fc.write(line + "\n")
            fl.write(json.dumps(meta) + "\n")
    return calls, labels
