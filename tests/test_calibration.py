"""Isotonic calibration, threshold selection and calibration/policy binding."""
import json
import random

from hypothesis import given
from hypothesis import strategies as st

from voiceaudit.calibration import Calibrator, calibration_path, checked_calibration, pav

ROUTING = {"asr_floor": 0.55, "default_tau_violation": 0.85, "default_tau_review": 0.3,
           "target_auto_precision": 0.97, "review_floor": 0.2, "min_calibration_support": 30}


@given(st.lists(st.tuples(st.floats(0, 1), st.integers(0, 1)), min_size=1, max_size=200))
def test_pav_is_monotone_and_complete(points):
    blocks = pav(points)
    assert sum(b[3] for b in blocks) == len(points)
    rates = [b[2] / b[3] for b in blocks]
    assert all(a < b for a, b in zip(rates, rates[1:]))          # strictly increasing after pooling
    assert all(b[0] <= b[1] for b in blocks)
    assert all(x[1] < y[0] for x, y in zip(blocks, blocks[1:]))  # ordered, disjoint


def _pairs(seed=0):
    rng = random.Random(seed)
    pts = [(0.95, 1)] * 300 + [(0.95, 0)] * 2          # strong evidence: ~99% true
    pts += [(0.6, rng.random() < 0.5) for _ in range(200)]   # weak evidence: coin flip
    pts += [(0.3, 0)] * 100
    return {"R": [(x, int(y)) for x, y in pts]}


def test_fit_threshold_meets_target_per_decision():
    cal = Calibrator(Calibrator.fit(_pairs(), ROUTING, "test"), ROUTING)
    tau_v, tau_r = cal.thresholds("R")
    assert cal.prob("R", 0.95) >= tau_v >= 0.97         # strong evidence auto-violates
    assert cal.prob("R", 0.6) < tau_v                   # a coin flip never does
    assert tau_r == ROUTING["review_floor"]


def test_probability_is_monotone_and_bounded():
    cal = Calibrator(Calibrator.fit(_pairs(), ROUTING, "test"), ROUTING)
    xs = [i / 100 for i in range(101)]
    ps = [cal.prob("R", x) for x in xs]
    assert all(0.0 <= p <= 1.0 for p in ps)
    assert all(a <= b for a, b in zip(ps, ps[1:]))


def test_no_upward_extrapolation_below_the_data():
    cal = Calibrator(Calibrator.fit({"R": [(0.8, 1)] * 40 + [(0.9, 1)] * 40}, ROUTING, "t"), ROUTING)
    assert cal.prob("R", 0.1) <= 0.1                    # unseen weak evidence keeps its raw score


def test_small_support_falls_back_to_defaults():
    cal = Calibrator(Calibrator.fit({"R": [(0.9, 1)] * 5}, ROUTING, "t"), ROUTING)
    assert cal.thresholds("R") == (ROUTING["default_tau_violation"], ROUTING["default_tau_review"])


def test_fit_is_deterministic():
    assert Calibrator.fit(_pairs(), ROUTING, "t") == Calibrator.fit(_pairs(), ROUTING, "t")


def test_shipped_calibration_matches_shipped_policy(policy, calibration_file):
    data = json.loads(calibration_file.read_text(encoding="utf-8"))
    assert data["policy_fingerprint"] == policy.fingerprint, "re-run `voiceaudit calibrate` after editing the policy"
    assert checked_calibration(calibration_file, policy) == calibration_file


def test_stale_calibration_is_refused(policy, calibration_file, tmp_path, capsys):
    data = json.loads(calibration_file.read_text(encoding="utf-8"))
    data["policy_fingerprint"] = "0000000000000000"
    stale = tmp_path / "cal.json"
    stale.write_text(json.dumps(data), encoding="utf-8")
    assert checked_calibration(stale, policy) is None
    assert "identity calibration" in capsys.readouterr().err


def test_none_selects_identity():
    assert calibration_path("none") is None
