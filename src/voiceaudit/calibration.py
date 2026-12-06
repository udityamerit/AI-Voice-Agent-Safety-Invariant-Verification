"""Score calibration (isotonic regression) and threshold selection.

Raw rule scores rank evidence; they are not probabilities. For each rule we
fit an isotonic (monotone non-decreasing) map  score -> P(violation)  on a
labelled calibration corpus with the Pool-Adjacent-Violators algorithm,
shrink every block towards 1/2 with a Jeffreys prior (so a block with 3
examples cannot claim probability 1.0), and choose the smallest
auto-violation threshold whose empirical precision on the calibration set
meets the policy target. Everything below that threshold but above the
review floor goes to human review.

Deterministic rules (contact hours, DNC, duplicate execution) produce score
1.0 from structured facts and bypass calibration.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from bisect import bisect_right
from pathlib import Path

JEFFREYS = 0.5
DEFAULT_CALIBRATION = Path(__file__).resolve().parents[2] / "policies" / "calibration.json"


def calibration_path(path=None) -> Path | None:
    """Explicit path, else $VOICEAUDIT_CALIBRATION, else policies/calibration.json
    if present. The literal value ``none`` selects identity calibration."""
    if not path:
        path = os.environ.get("VOICEAUDIT_CALIBRATION")
    if path:
        return None if str(path).lower() == "none" else Path(path)
    return DEFAULT_CALIBRATION if DEFAULT_CALIBRATION.exists() else None


def checked_calibration(path, policy) -> Path | None:
    """Resolve a calibration file and refuse one fitted for a different policy.

    Calibration maps *this* policy's raw scores to probabilities; after any
    lexicon or rule edit those scores mean something else. A stale file is
    therefore dropped (identity calibration, conservative default thresholds)
    with a warning, rather than silently mis-routing calls.
    """
    path = calibration_path(path)
    if path is None:
        return None
    with open(path, encoding="utf-8") as fh:
        fp = json.load(fh).get("policy_fingerprint")
    if fp != policy.fingerprint:
        print(f"warning: {path} was fitted for policy {fp}, not {policy.fingerprint}; "
              "using identity calibration. Re-run `voiceaudit calibrate`.", file=sys.stderr)
        return None
    return path


def pav(points: list[tuple[float, int]]) -> list[tuple[float, float, int, int]]:
    """Pool-Adjacent-Violators on (score, label) pairs.

    Returns blocks (x_lo, x_hi, positives, count) with non-decreasing rate.
    Equal scores always share a block (ties cannot be ordered).
    """
    if not points:
        return []
    # Aggregate ties FIRST. Pooling point by point let the first negative of a
    # tie group, sorted before its positives, merge with lower blocks before the
    # group was complete, over-pooling strong evidence (found by
    # tests/test_calibration.py::test_fit_threshold_meets_target_per_decision).
    agg: dict[float, list[int]] = {}
    for x, y in points:
        a = agg.setdefault(x, [0, 0])
        a[0] += y
        a[1] += 1
    blocks: list[list] = []  # [x_lo, x_hi, pos, n]
    for x in sorted(agg):
        blocks.append([x, x, agg[x][0], agg[x][1]])
        while len(blocks) > 1 and blocks[-2][2] * blocks[-1][3] >= blocks[-1][2] * blocks[-2][3]:
            # previous rate >= current rate: merge (non-strict keeps blocks minimal)
            lo = blocks.pop(-2)
            cur = blocks[-1]
            cur[0] = lo[0]
            cur[2] += lo[2]
            cur[3] += lo[3]
    return [tuple(b) for b in blocks]


class Calibrator:
    def __init__(self, data: dict, routing: dict):
        self.data = data
        self.routing = routing
        self.rules = data.get("rules", {})
        self.cal_id = data.get("id", "identity")
        self._x = {r: [b[0] for b in v["blocks"]] for r, v in self.rules.items()}
        self._p = {r: [b[2] for b in v["blocks"]] for r, v in self.rules.items()}

    @classmethod
    def identity(cls, routing: dict) -> "Calibrator":
        return cls({"id": "identity", "rules": {}}, routing)

    @classmethod
    def load(cls, path, routing: dict) -> "Calibrator":
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh), routing)

    def prob(self, rule: str, score: float) -> float:
        xs = self._x.get(rule)
        if not xs:
            return score
        k = bisect_right(xs, score) - 1
        if k < 0:
            # Weaker than any evidence seen during calibration: do not
            # extrapolate the lowest block upwards (it may be all-positive);
            # fall back to the raw score, which is itself a conservative
            # probability-like value, so unseen weak evidence goes to review.
            return min(score, self._p[rule][0])
        return self._p[rule][k]

    def thresholds(self, rule: str) -> tuple[float, float]:
        r = self.rules.get(rule)
        if r is None:
            return self.routing["default_tau_violation"], self.routing["default_tau_review"]
        return r["tau_violation"], r["tau_review"]

    # ------------------------------------------------------------------
    @staticmethod
    def fit(pairs: dict[str, list[tuple[float, int]]], routing: dict, source: str) -> dict:
        """Fit per-rule maps. ``pairs[rule]`` = [(raw_score, is_true_violation)]."""
        target = routing["target_auto_precision"]
        floor = routing["review_floor"]
        min_n = routing["min_calibration_support"]
        out: dict = {"source": source, "target_auto_precision": target, "rules": {}}
        for rule in sorted(pairs):
            pts = pairs[rule]
            if len(pts) < min_n or all(x >= 1.0 for x, _ in pts):
                continue
            blocks = pav(pts)
            probs = []
            running = 0.0
            for lo, hi, pos, n in blocks:
                p = (pos + JEFFREYS) / (n + 2 * JEFFREYS)
                running = max(running, p)          # keep monotone after shrinkage
                probs.append(round(running, 6))
            # Per-decision criterion: a finding auto-violates only if its *own*
            # calibrated probability meets the target (which also makes the
            # flagged set meet it). A set-level criterion would let a large,
            # clean high-score block "carry" a weak block below it, and that
            # breaks as soon as the score mix shifts on new data.
            tau_v = 1.01                            # default: never auto-violate
            for v in sorted(set(probs)):
                chosen = [b for b, p in zip(blocks, probs) if p >= v]
                tp = sum(b[2] for b in chosen)
                total = sum(b[3] for b in chosen)
                if v >= target and total and tp / total >= target:
                    tau_v = v
                    break
            out["rules"][rule] = {
                "blocks": [[blocks[i][0], blocks[i][1], probs[i], blocks[i][3]] for i in range(len(blocks))],
                "tau_violation": tau_v,
                "tau_review": floor,
                "support": len(pts),
                "positives": sum(y for _, y in pts),
            }
        blob = json.dumps(out, sort_keys=True).encode()
        out["id"] = "cal-" + hashlib.sha256(blob).hexdigest()[:12]
        return out


# -- calibration quality ------------------------------------------------
def reliability(probs: list[float], labels: list[int], bins: int = 10) -> list[dict]:
    table = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if not idx:
            continue
        mp = sum(probs[i] for i in idx) / len(idx)
        fr = sum(labels[i] for i in idx) / len(idx)
        table.append({"lo": lo, "hi": hi, "n": len(idx), "mean_p": round(mp, 4), "frac_pos": round(fr, 4)})
    return table


def ece(probs: list[float], labels: list[int], bins: int = 10) -> float:
    n = len(probs)
    if n == 0:
        return 0.0
    return round(sum(r["n"] / n * abs(r["mean_p"] - r["frac_pos"]) for r in reliability(probs, labels, bins)), 4)


def brier(probs: list[float], labels: list[int]) -> float:
    if not probs:
        return 0.0
    return round(sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(probs), 4)
