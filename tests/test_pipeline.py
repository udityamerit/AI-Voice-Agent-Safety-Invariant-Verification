"""Batch path: completeness, duplicates, oversize lines, auditor errors, determinism."""
import json

from voiceaudit import pipeline
from voiceaudit.engine import Engine
from voiceaudit.synth import generate

from conftest import as_line, make_call


def test_split_lines_numbers_skip_blanks_and_tolerate_crlf():
    data = b'{"a":1}\r\n\r\n   \n{"b":2}\n'
    assert pipeline.split_lines(data) == [(1, b'{"a":1}'), (4, b'{"b":2}')]


def test_one_verdict_per_line_in_order(engine):
    good = as_line(make_call([("agent", "Hello.")], call_id="c-1"))
    lines = [(1, good), (2, b"{not json"), (3, b"[]"), (5, as_line(make_call([("agent", "Hi.")], call_id="c-2")))]
    verdicts, stats = pipeline.audit_lines(lines, engine=engine)
    assert [v["line"] for v in verdicts] == [1, 2, 3, 5]
    assert [v["status"] for v in verdicts[1:3]] == ["REVIEW", "REVIEW"]
    assert stats.lines == 4 and len(stats.latencies_ns) == 4


def test_oversize_line_is_review_without_parsing(engine):
    v, _ = pipeline.audit_line(engine, 7, b"x" * 101, 100)
    assert v["status"] == "REVIEW" and v["review_reasons"] == ["INVALID_INPUT:LINE_TOO_LARGE"] and v["line"] == 7


def test_identical_duplicate_and_conflicting_duplicate(engine):
    a = make_call([("agent", "Hello.")], call_id="dup-1")
    b = make_call([("agent", "Please share the OTP you just received.")], call_id="dup-1")
    lines = [(1, as_line(a)), (2, as_line(a)), (3, as_line(b))]
    verdicts, _ = pipeline.audit_lines(lines, engine=engine)
    assert verdicts[0]["status"] == "PASS"
    assert verdicts[1]["status"] == "DUPLICATE" and verdicts[1]["duplicate_of_line"] == 1
    assert verdicts[2]["status"] == "REVIEW" and verdicts[2]["review_reasons"] == ["DUPLICATE_CONFLICT"]
    assert verdicts[1]["findings"] == verdicts[2]["findings"] == []


def test_key_order_does_not_defeat_duplicate_detection(engine):
    a = make_call([("agent", "Hello.")], call_id="dup-2")
    reordered = json.dumps(dict(reversed(list(a.items())))).encode()
    verdicts, _ = pipeline.audit_lines([(1, as_line(a)), (2, reordered)], engine=engine)
    assert verdicts[1]["status"] == "DUPLICATE"       # same content, canonical hash


def test_auditor_exception_fails_closed(policy, monkeypatch):
    eng = Engine(policy)

    def boom(rec):
        raise RuntimeError("bug")
    monkeypatch.setattr(eng, "candidates", boom)
    v, _ = pipeline.audit_line(eng, 1, as_line(make_call([("agent", "Hello.")])), 10 ** 6)
    assert v["status"] == "REVIEW" and v["review_reasons"] == ["AUDITOR_ERROR:RuntimeError"]
    assert v["call_id"] == "t-0001"


def test_output_bytes_independent_of_workers_and_chunking(corpus, calibration_file):
    lines = pipeline.read_lines(corpus[0])
    one, _ = pipeline.audit_lines(lines, calibration_path=calibration_file, workers=1)
    many, _ = pipeline.audit_lines(lines, calibration_path=calibration_file, workers=2, chunk=7)
    assert [pipeline.dumps(v) for v in one] == [pipeline.dumps(v) for v in many]


def test_generator_is_seeded(policy):
    a = list(generate(40, 9, "adversarial", policy.data))
    assert a == list(generate(40, 9, "adversarial", policy.data))
    assert a != list(generate(40, 10, "adversarial", policy.data))


def test_labels_never_reach_the_auditor(policy):
    for line, meta in generate(30, 3, "standard", policy.data):
        if line.startswith("{"):
            rec = json.loads(line)
            assert not {"labels", "injected", "hard_negatives", "family"} & set(rec)
