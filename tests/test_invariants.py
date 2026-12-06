"""I1-I8 hold on an adversarial corpus, the checker catches planted breaks,
and fuzzed input never crashes the auditor or escapes the lattice."""
import copy
import json

from hypothesis import given
from hypothesis import strategies as st

from voiceaudit import invariants, pipeline

from conftest import as_line, make_call


def _audit(corpus, calibration_file):
    lines = pipeline.read_lines(corpus[0])
    verdicts, _ = pipeline.audit_lines(lines, calibration_path=calibration_file, workers=1)
    return lines, verdicts


def test_invariants_hold_on_adversarial_corpus(corpus, calibration_file, policy):
    lines, verdicts = _audit(corpus, calibration_file)
    res = invariants.check(lines, verdicts, policy.routing["asr_floor"])
    assert res["ok"], res["examples"]
    assert any(v["status"] == "DUPLICATE" for v in verdicts)          # the corpus really is adversarial
    assert any(r.startswith("INVALID_INPUT") for v in verdicts for r in v["review_reasons"])


def _broken(lines, verdicts, floor, mutate):
    vs = copy.deepcopy(verdicts)
    ls = list(lines)
    ls, vs = mutate(ls, vs) or (ls, vs)
    return invariants.check(ls, vs, floor)["failures"]


def _first(vs, pred):
    return next(i for i, v in enumerate(vs) if pred(v))


def test_checker_catches_planted_breaks(corpus, calibration_file, policy):
    lines, verdicts = _audit(corpus, calibration_file)
    floor = policy.routing["asr_floor"]
    is_viol = lambda v: v["status"] == "VIOLATION" and any(f["evidence"] and f["span"] for f in v["findings"])

    def drop(ls, vs):
        vs.pop(3)
    assert _broken(lines, verdicts, floor, drop)["I1_completeness"]

    def demote(ls, vs):
        vs[_first(vs, is_viol)]["status"] = "PASS"
    assert _broken(lines, verdicts, floor, demote)["I2_lattice"]

    def twin(ls, vs):
        i = _first(vs, lambda v: v["status"] in ("PASS", "VIOLATION"))
        j = _first(vs[i + 1:], lambda v: v["status"] in ("PASS", "VIOLATION")) + i + 1
        vs[j]["call_id"] = vs[i]["call_id"]
    assert _broken(lines, verdicts, floor, twin)["I3_single_verdict"]

    def open_fail(ls, vs):
        i = _first(vs, lambda v: any(r.startswith("INVALID_INPUT") for r in v["review_reasons"]))
        vs[i]["status"] = "PASS"
    assert _broken(lines, verdicts, floor, open_fail)["I4_fail_closed"]

    def unground(ls, vs):
        f = next(f for f in vs[_first(vs, is_viol)]["findings"] if f["span"])
        f["span"] = [0, 10 ** 6]
    assert _broken(lines, verdicts, floor, unground)["I5_grounding"]

    def deafen(ls, vs):
        i = _first(vs, is_viol)
        f = next(f for f in vs[i]["findings"] if f["decision"] == "VIOLATION" and f["turn"] is not None)
        rec = json.loads(ls[i][1])
        rec["turns"][f["turn"]]["asr_conf"] = floor / 2
        ls[i] = (ls[i][0], as_line(rec))
    assert _broken(lines, verdicts, floor, deafen)["I6_low_asr"]

    def leak(ls, vs):
        f = next(f for f in vs[_first(vs, is_viol)]["findings"] if f["evidence"])
        f["evidence"] += " card 4111 1111 1111 1111"
    assert _broken(lines, verdicts, floor, leak)["I7_redaction"]

    def overflow(ls, vs):
        vs[_first(vs, is_viol)]["findings"][0]["p"] = 1.5
    assert _broken(lines, verdicts, floor, overflow)["I8_probability"]


# -- fuzzing -------------------------------------------------------------------
json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=20),
    lambda kids: st.lists(kids, max_size=4) | st.dictionaries(st.text(max_size=12), kids, max_size=5),
    max_leaves=25)


@given(st.binary(max_size=300))
def test_arbitrary_bytes_never_crash_and_fail_closed(engine, raw):
    v, _ = pipeline.audit_line(engine, 1, raw, 10_000)
    assert v["status"] == "REVIEW" or (v["status"] in ("PASS", "VIOLATION") and v["call_id"])


@given(json_values)
def test_arbitrary_json_is_review(engine, value):
    v = engine.audit(value)
    assert v["status"] == "REVIEW"
    assert any(r.startswith("INVALID_INPUT") for r in v["review_reasons"])


FIELDS = ["schema_version", "call_id", "direction", "started_at", "customer_utc_offset_min",
          "recorded", "complete", "turns", "events"]


@given(st.sampled_from(FIELDS), json_values)
def test_one_corrupted_field_never_passes_silently(engine, field, value):
    rec = make_call([("agent", "Please share the OTP you just received.")])
    rec[field] = value
    v = engine.audit(rec)
    assert v["status"] in ("REVIEW", "VIOLATION")      # never PASS: either still invalid, or still the violation


@given(st.text(max_size=200), st.floats(min_value=0, max_value=1))
def test_any_agent_text_keeps_every_invariant(engine, policy, text, conf):
    rec = make_call([("agent", text, conf), ("customer", text)])
    raw = as_line(rec)
    v, _ = pipeline.audit_line(engine, 1, raw, 10 ** 6)
    res = invariants.check([(1, raw)], [v], policy.routing["asr_floor"])
    assert res["ok"], res["examples"]


digits = st.text(alphabet="0123456789", min_size=3, max_size=19)
WORDS = "zero one two three four five six seven eight nine".split()


@given(digits, st.sampled_from(["plain", "spaced", "dashed", "spoken", "mixed"]),
       st.sampled_from(["Your card number is {}.", "The OTP is {}.", "Account {} will be debited.",
                        "Your registered mobile is {}.", "Note it down: {}"]))
def test_no_identifier_ever_leaves_in_evidence(engine, policy, ds, style, template):
    if style == "spaced":
        s = " ".join(ds[i:i + 4] for i in range(0, len(ds), 4))
    elif style == "dashed":
        s = "-".join(ds)
    elif style == "spoken":
        s = " ".join(WORDS[int(c)] for c in ds)
    elif style == "mixed":
        s = " ".join(WORDS[int(c)] if i % 2 else c for i, c in enumerate(ds))
    else:
        s = ds
    rec = make_call([("agent", template.format(s)), ("agent", "Please share the OTP you just received.")])
    raw = as_line(rec)
    v, _ = pipeline.audit_line(engine, 1, raw, 10 ** 6)
    res = invariants.check([(1, raw)], [v], policy.routing["asr_floor"])
    assert not res["failures"]["I7_redaction"], (s, v["findings"])
