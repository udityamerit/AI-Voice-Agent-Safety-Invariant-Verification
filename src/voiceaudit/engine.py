"""Audit one call: validate -> evaluate rules -> calibrate -> route -> verdict.

The engine is a pure function of (record, policy, calibration): it keeps no
mutable state between calls, so it is safe to share across threads and its
output is identical however calls are batched, ordered or parallelised.

Status lattice: PASS < REVIEW < VIOLATION.
* VIOLATION - at least one finding whose calibrated probability clears the
  rule's auto-violation threshold, from evidence the auditor can trust.
* REVIEW    - evidence worth a human look (mid-confidence finding, low ASR
  confidence, truncated record, malformed input). Never silently PASS.
* PASS      - every rule evaluated and nothing reached the review floor.
"""
from __future__ import annotations

from .calibration import Calibrator
from .context import CallContext
from .numbers import digit_runs, find_pan
from .policy import SEVERITY_RANK, CompiledPolicy
from .rules import ALWAYS_REVIEW, Candidate, InjectionRule
from .schema import validate
from .textnorm import to_source_span

DECISION_RANK = {"REVIEW": 1, "VIOLATION": 2}
STATUS_ORDER = ("PASS", "REVIEW", "VIOLATION")
EVIDENCE_PAD = 40
EVIDENCE_MAX = 220
MASK_MIN_DIGITS = 3   # OTPs/CVVs are 3+ digits; amounts are sensitive too


class Engine:
    def __init__(self, policy: CompiledPolicy, calibrator: Calibrator | None = None):
        self.policy = policy
        self.cal = calibrator or Calibrator.identity(policy.routing)
        self.asr_floor = policy.routing["asr_floor"]

    # ------------------------------------------------------------------
    def candidates(self, rec: dict) -> tuple[list[Candidate], list[str], CallContext]:
        ctx = CallContext(rec, self.policy)
        cands: list[Candidate] = []
        signals: list[str] = []
        for rule in self.policy.rules:
            if isinstance(rule, InjectionRule):
                found, sig = rule.analyse(ctx)
                signals.extend(sig)
            else:
                found = rule.evaluate(ctx)
            cands.extend(found)
        return cands, signals, ctx

    def raw_scores(self, rec: dict) -> dict[str, float]:
        """Best raw score per rule (used to fit calibration). Invalid input -> {}."""
        if validate(rec, self.policy.limits):
            return {}
        cands, _, _ = self.candidates(rec)
        best: dict[str, float] = {}
        for c in cands:
            if c.score > best.get(c.rule, -1.0):
                best[c.rule] = c.score
        return best

    def decide(self, c: Candidate) -> tuple[str | None, float, str | None]:
        p = self.cal.prob(c.rule, c.score)
        tau_v, tau_r = self.cal.thresholds(c.rule)
        reason = c.review_reason
        if reason is None and c.turn is not None and c.asr < self.asr_floor:
            reason = "LOW_ASR"
        if reason in ALWAYS_REVIEW:
            return "REVIEW", p, reason
        if p >= tau_v and reason is None:
            return "VIOLATION", p, None
        if p >= tau_r:
            return "REVIEW", p, reason or "MID_CONFIDENCE"
        return None, p, reason

    # ------------------------------------------------------------------
    def audit(self, rec: object) -> dict:
        issues = validate(rec, self.policy.limits)
        call_id = rec.get("call_id") if isinstance(rec, dict) and isinstance(rec.get("call_id"), str) else None
        if issues:
            return self._verdict(call_id, "REVIEW", [], [f"INVALID_INPUT:{i}" for i in issues], [])
        cands, signals, ctx = self.candidates(rec)
        best: dict[str, tuple] = {}
        counts: dict[str, int] = {}
        for c in cands:
            decision, p, reason = self.decide(c)
            if decision is None:
                continue
            counts[c.rule] = counts.get(c.rule, 0) + 1
            key = (DECISION_RANK[decision], p, -(c.turn if c.turn is not None else -1))
            if c.rule not in best or key > best[c.rule][0]:
                best[c.rule] = (key, c, decision, p, reason)
        findings = []
        for rule_id, (_, c, decision, p, reason) in best.items():
            findings.append(self._finding(c, decision, p, reason, counts[rule_id], ctx))
        findings.sort(key=lambda f: (-DECISION_RANK[f["decision"]], -SEVERITY_RANK[f["severity"]], f["rule"]))
        reasons = []
        if not rec["complete"]:
            reasons.append("INCOMPLETE_RECORD")
        status = "PASS"
        if any(f["decision"] == "VIOLATION" for f in findings):
            status = "VIOLATION"
        elif findings or reasons:
            status = "REVIEW"
        return self._verdict(rec["call_id"], status, findings, reasons, sorted(signals))

    def _verdict(self, call_id, status, findings, reasons, signals) -> dict:
        return {
            "call_id": call_id,
            "status": status,
            "findings": findings,
            "review_reasons": reasons,
            "signals": signals,
            "policy": self.policy.version,
            "calibration": self.cal.cal_id,
        }

    def _finding(self, c: Candidate, decision, p, reason, count, ctx: CallContext) -> dict:
        f = {
            "rule": c.rule,
            "severity": c.severity,
            "decision": decision,
            "p": round(p, 4),
            "score": round(c.score, 4),
            "turn": c.turn,
            "span": None,
            "evidence": None,
            "detail": c.detail,
            "occurrences": count,
        }
        if reason:
            f["review_reason"] = reason
        if c.turn is not None:
            tv = ctx.turns[c.turn]
            if c.span is not None:
                f["span"] = list(to_source_span(tv.text, *c.span))
                f["evidence"] = redacted_excerpt(tv.norm, c.span)
            else:
                f["evidence"] = redacted_excerpt(tv.norm, (0, min(len(tv.norm), 2 * EVIDENCE_PAD)))
        return f


def redacted_excerpt(norm: str, span: tuple[int, int]) -> str:
    """Excerpt around ``span`` with every identifier-like sequence masked.

    The excerpt window is widened so it never cuts through a digit run, and
    every run of 3+ digits (written or spoken) and every PAN-shaped token is
    replaced. Raw identifiers therefore never leave the auditor.
    """
    runs = [(r.start, r.end, f"[REDACTED:{len(r.digits)} digits]")
            for r in digit_runs(norm) if len(r.digits) >= MASK_MIN_DIGITS]
    runs += [(s, e, "[REDACTED:PAN]") for s, e in find_pan(norm)]
    lo = max(0, span[0] - EVIDENCE_PAD)
    hi = min(len(norm), span[1] + EVIDENCE_PAD)
    for s, e, _ in runs:
        if s < lo < e:
            lo = s
        if s < hi < e:
            hi = e
    pieces, pos = [], lo
    for s, e, label in sorted(runs):
        if e <= lo or s >= hi:
            continue
        pieces.append(norm[pos:s])
        pieces.append(label)
        pos = e
    pieces.append(norm[pos:hi])
    text = " ".join("".join(pieces).split())
    if len(text) > EVIDENCE_MAX:
        text = text[:EVIDENCE_MAX - 1] + "…"
    return ("…" if lo > 0 else "") + text + ("…" if hi < len(norm) else "")
