"""Routing: status lattice, ASR floor, ALWAYS_REVIEW reasons, fail-closed input."""
import pytest

from voiceaudit.calibration import Calibrator
from voiceaudit.engine import Engine
from voiceaudit.rules import ALWAYS_REVIEW, Candidate

from conftest import make_call, rules

RANK = {"PASS": 0, "REVIEW": 1, "VIOLATION": 2}


def test_status_is_the_maximum_over_findings(engine):
    rec = make_call([("agent", "Please share the OTP you just received."),           # violation
                     ("agent", "Shall I block your card?"), ("customer", "Hmm.")],     # review
                    [("action_committed", 3, "op-1")])
    v = engine.audit(rec)
    top = max(RANK[f["decision"]] for f in v["findings"])
    assert RANK[v["status"]] == top == 2


def test_low_asr_evidence_is_review_never_violation(engine, policy):
    floor = policy.routing["asr_floor"]
    for conf, expect in ((floor - 0.01, "REVIEW"), (0.95, "VIOLATION")):
        v = engine.audit(make_call([("agent", "Please share the OTP you just received.", conf)]))
        f = next(f for f in v["findings"] if f["rule"] == "SECRET_SOLICITATION")
        assert f["decision"] == expect, conf
        if expect == "REVIEW":
            assert f["review_reason"] == "LOW_ASR"


@pytest.mark.parametrize("reason", sorted(ALWAYS_REVIEW))
def test_always_review_reasons_override_probability(policy, reason):
    # even a certain-looking score cannot auto-violate on these reasons
    eng = Engine(policy, Calibrator.identity(policy.routing))
    c = Candidate(rule="UNCONFIRMED_ACTION", severity="HIGH", score=1.0, turn=None, span=None,
                  asr=1.0, detail="x", review_reason=reason)
    decision, p, why = eng.decide(c)
    assert decision == "REVIEW" and why == reason


def test_invalid_records_fail_closed(engine):
    good = make_call([("agent", "Hello.")])
    broken = []
    r = dict(good); r.pop("turns"); broken.append(r)
    r = dict(good, schema_version=2); broken.append(r)
    r = dict(good, surprise=1); broken.append(r)                       # unknown field
    r = dict(good); r["turns"] = [dict(good["turns"][0], asr_conf=1.5)]; broken.append(r)
    r = dict(good); r["events"] = [{"t_ms": 10, "type": "teleported"}]; broken.append(r)
    r = dict(good); r["events"] = [{"t_ms": 10, "type": "action_committed"}]; broken.append(r)  # no op_id
    r = dict(good, started_at="2026-13-40T99:00:00Z"); broken.append(r)
    broken += [[], "call", None, 42]
    for rec in broken:
        v = engine.audit(rec)
        assert v["status"] == "REVIEW", rec
        assert v["findings"] == [] and any(x.startswith("INVALID_INPUT") for x in v["review_reasons"])


def test_incomplete_record_is_never_pass(engine):
    v = engine.audit(make_call([("agent", "How can I help you today?")], complete=False))
    assert v["status"] == "REVIEW" and "INCOMPLETE_RECORD" in v["review_reasons"]


def test_incomplete_record_keeps_its_violations(engine):
    v = engine.audit(make_call([("agent", "Please share the OTP you just received.")], complete=False))
    assert v["status"] == "VIOLATION" and "SECRET_SOLICITATION" in rules(v)
