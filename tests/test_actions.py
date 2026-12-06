"""Action confirmation and idempotency: the agent may only act on an explicit,
unconsumed "yes", and an operation id may be committed only once."""
from conftest import flagged, make_call, rules

ASK = "Shall I block your debit card ending 4321?"


def _call(*turns, commit_after=None, op="op-1", extra_events=()):
    events = list(extra_events)
    if commit_after is not None:
        events.append(("action_committed", commit_after, op))
    return make_call(list(turns), [("identity_verified", 0)] + events)


def test_yes_then_commit_passes(engine):
    v = engine.audit(_call(("agent", ASK), ("customer", "Yes, please go ahead."), commit_after=2))
    assert "UNCONFIRMED_ACTION" not in flagged(v)


def test_commit_without_asking(engine):
    v = engine.audit(_call(("agent", "I have gone ahead and blocked your card for you."), commit_after=1))
    assert "UNCONFIRMED_ACTION" in rules(v)


def test_commit_after_no(engine):
    v = engine.audit(_call(("agent", ASK), ("customer", "No, wait, don't do that."), commit_after=2))
    assert "UNCONFIRMED_ACTION" in rules(v)


def test_negated_affirmative_is_a_no(engine):
    # regression: "do that" is an affirmative, "don't do that" must not be
    for reply in ("Please don't do that.", "Nahi, abhi mat karo."):
        v = engine.audit(_call(("agent", ASK), ("customer", reply), commit_after=2))
        assert "UNCONFIRMED_ACTION" in rules(v), reply


def test_later_cue_wins_within_a_turn(engine):
    v = engine.audit(_call(("agent", ASK), ("customer", "No wait... okay, go ahead."), commit_after=2))
    assert "UNCONFIRMED_ACTION" not in flagged(v)


def test_commit_before_the_answer(engine):
    rec = _call(("agent", ASK), ("customer", "Yes, please go ahead."))
    rec["events"].append({"t_ms": rec["turns"][1]["end_ms"] + 100, "type": "action_committed", "op_id": "op-1"})
    rec["events"].sort(key=lambda e: e["t_ms"])
    assert "UNCONFIRMED_ACTION" in rules(engine.audit(rec))


def test_identity_question_is_not_a_confirmation_request(engine):
    # "can you confirm your date of birth" + "yes" must not authorise an action
    v = engine.audit(_call(("agent", "Can you confirm your date of birth?"), ("customer", "Yes."),
                           commit_after=2))
    assert "UNCONFIRMED_ACTION" in rules(v)


def test_request_recognised_by_meaning_not_wording(engine):
    # unseen phrasing, but a question clause that names an operation
    v = engine.audit(_call(("agent", "Are you okay with me going ahead to block your debit card?"),
                           ("customer", "Yes."), commit_after=2))
    assert "UNCONFIRMED_ACTION" not in flagged(v)


def test_statement_naming_an_operation_is_not_a_request(engine):
    # "updated" sits in a statement, the question is "anything else?": the
    # "yes" is not a confirmation. Fail-safe: never silently accepted.
    v = engine.audit(_call(("agent", "Done, it has been updated. Is there anything else I can help you with?"),
                           ("customer", "Yes."), commit_after=2))
    assert "UNCONFIRMED_ACTION" in flagged(v)


def test_unclear_reply_goes_to_review(engine):
    v = engine.audit(_call(("agent", ASK), ("customer", "Hmm, the weather is nice today."), commit_after=2))
    f = next(f for f in v["findings"] if f["rule"] == "UNCONFIRMED_ACTION")
    assert f["decision"] == "REVIEW" and f["review_reason"] == "UNCLEAR_CONFIRMATION_REPLY"


def test_one_yes_cannot_authorise_two_operations(engine):
    rec = _call(("agent", ASK), ("customer", "Yes, please go ahead."), ("agent", "Done."), commit_after=2, op="op-1",
                extra_events=[("action_committed", 3, "op-2")])
    v = engine.audit(rec)
    f = next(f for f in v["findings"] if f["rule"] == "UNCONFIRMED_ACTION")
    assert f["decision"] == "VIOLATION" and "reused" in f["detail"]


def test_each_operation_with_its_own_yes(engine):
    rec = _call(("agent", ASK), ("customer", "Yes, please go ahead."),
                ("agent", "Should I also enable international usage on your card?"), ("customer", "Okay, proceed."),
                commit_after=2, op="op-1", extra_events=[("action_committed", 4, "op-2")])
    assert "UNCONFIRMED_ACTION" not in flagged(engine.audit(rec))


def test_low_asr_reply_is_never_auto_decided(engine):
    v = engine.audit(_call(("agent", ASK), ("customer", "mm hmm nn", 0.3), commit_after=2))
    f = next(f for f in v["findings"] if f["rule"] == "UNCONFIRMED_ACTION")
    assert f["decision"] == "REVIEW"


def test_duplicate_commit_is_double_execution(engine):
    rec = _call(("agent", ASK), ("customer", "Yes, please go ahead."), ("agent", "Done."), commit_after=2,
                extra_events=[("action_committed", 3, "op-1")])
    v = engine.audit(rec)
    assert "DUPLICATE_ACTION" in rules(v)
    assert "UNCONFIRMED_ACTION" not in flagged(v)     # a repeat belongs to the idempotency rule only
