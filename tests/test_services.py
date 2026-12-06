"""Inbox watcher (exactly-once, crash recovery) and the HTTP API."""
import http.client
import json
import os
import socket
import threading

import pytest

from voiceaudit import pipeline
from voiceaudit.server import make_server
from voiceaudit.watch import LEDGER, watch

from conftest import as_line, make_call

QUIET = dict(log=lambda m: None, once=True, poll_s=0.01, settle_s=0.0)


def _file(path, *recs):
    path.write_bytes(b"".join(as_line(r) + b"\n" for r in recs))


@pytest.fixture
def boxes(tmp_path):
    (tmp_path / "in").mkdir()
    return tmp_path / "in", tmp_path / "out"


def _outputs(outbox):
    return sorted(p.name for p in outbox.iterdir() if p.name != LEDGER)


def test_same_bytes_are_audited_once(boxes, calibration_file):
    inbox, outbox = boxes
    _file(inbox / "a.jsonl", make_call([("agent", "Hello.")]))
    (inbox / "copy.jsonl").write_bytes((inbox / "a.jsonl").read_bytes())
    r1 = watch(inbox, outbox, calibration_path=calibration_file, **QUIET)
    assert len(r1["processed"]) == 1 and len(_outputs(outbox)) == 1
    r2 = watch(inbox, outbox, calibration_path=calibration_file, **QUIET)
    assert r2["processed"] == [] and len(_outputs(outbox)) == 1


def test_changed_content_is_a_new_job(boxes):
    inbox, outbox = boxes
    _file(inbox / "a.jsonl", make_call([("agent", "Hello.")]))
    watch(inbox, outbox, **QUIET)
    _file(inbox / "a.jsonl", make_call([("agent", "Please share the OTP you just received.")]))
    r = watch(inbox, outbox, **QUIET)
    assert len(r["processed"]) == 1 and len(_outputs(outbox)) == 2


def test_partial_and_hidden_files_are_ignored(boxes):
    inbox, outbox = boxes
    (inbox / "b.jsonl.part").write_bytes(b'{"half": ')
    (inbox / "b.jsonl.tmp").write_bytes(b'{"half": ')
    (inbox / ".hidden.jsonl").write_bytes(b"{}\n")
    assert watch(inbox, outbox, **QUIET)["processed"] == []


def test_file_still_being_written_waits(boxes):
    inbox, outbox = boxes
    _file(inbox / "a.jsonl", make_call([("agent", "Hello.")]))
    r = watch(inbox, outbox, log=lambda m: None, once=True, poll_s=0.01, settle_s=3600, max_polls=1)
    assert r["processed"] == []            # unchanged for less than settle_s, first sighting


def test_crash_between_output_and_ledger_is_recovered_without_reaudit(boxes):
    inbox, outbox = boxes
    _file(inbox / "a.jsonl", make_call([("agent", "Please share the OTP you just received.")]))
    watch(inbox, outbox, **QUIET)
    out = outbox / _outputs(outbox)[0]
    before = out.read_bytes()
    (outbox / LEDGER).unlink()                                    # simulate the crash window
    r = watch(inbox, outbox, **QUIET)
    assert r["processed"][0]["recovered"] is True
    assert out.read_bytes() == before and len(_outputs(outbox)) == 1


def test_torn_ledger_line_is_ignored(boxes):
    inbox, outbox = boxes
    _file(inbox / "a.jsonl", make_call([("agent", "Hello.")]))
    watch(inbox, outbox, **QUIET)
    with open(outbox / LEDGER, "ab") as fh:
        fh.write(b'{"sha256": "abc')                               # crash mid-append
    assert watch(inbox, outbox, **QUIET)["processed"] == []


def test_watch_output_equals_batch_output(boxes, calibration_file, corpus):
    inbox, outbox = boxes
    (inbox / "adv.jsonl").write_bytes(corpus[0].read_bytes())
    watch(inbox, outbox, calibration_path=calibration_file, **QUIET)
    batch, _ = pipeline.audit_lines(pipeline.read_lines(corpus[0]), calibration_path=calibration_file)
    expect = "".join(pipeline.dumps(v) + "\n" for v in batch).encode("utf-8")
    assert (outbox / _outputs(outbox)[0]).read_bytes() == expect


# -- HTTP API -------------------------------------------------------------------
@pytest.fixture(scope="module")
def api(calibration_file):
    srv = make_server("127.0.0.1", 0, calibration_path=calibration_file)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def _req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def _raw(port, request: bytes) -> int:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(request)
        return int(s.recv(64).split()[1])


def test_healthz_reports_policy_and_calibration(api, policy):
    status, body = _req(api, "GET", "/healthz")
    h = json.loads(body)
    assert status == 200 and h["policy_fingerprint"] == policy.fingerprint and h["calibration"].startswith("cal-")


def test_single_record(api, engine):
    rec = make_call([("agent", "Please share the OTP you just received.")])
    status, body = _req(api, "POST", "/v1/audit", as_line(rec), {"Content-Type": "application/json"})
    v = json.loads(body)
    assert status == 200 and v["status"] == "VIOLATION"
    expect, _ = pipeline.audit_line(engine, 1, as_line(rec), 10 ** 6)
    assert pipeline.dumps(v) == pipeline.dumps(expect)               # same engine, same bytes


def test_ndjson_batch_keeps_order_and_resolves_duplicates(api):
    a = as_line(make_call([("agent", "Hello.")], call_id="x-1"))
    body = b"\n".join([a, b"{oops", a]) + b"\n"
    status, out = _req(api, "POST", "/v1/audit", body, {"Content-Type": "application/x-ndjson"})
    vs = [json.loads(x) for x in out.splitlines()]
    assert status == 200 and [v["status"] for v in vs] == ["PASS", "REVIEW", "DUPLICATE"]


def test_http_errors(api):
    assert _req(api, "GET", "/nope")[0] == 404
    assert _req(api, "POST", "/v2/audit", b"{}")[0] == 404
    assert _raw(api, b"POST /v1/audit HTTP/1.1\r\nHost: x\r\n\r\n") == 411
    assert _raw(api, b"POST /v1/audit HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n\r\n") == 400
    assert _raw(api, b"POST /v1/audit HTTP/1.1\r\nHost: x\r\nContent-Length: 999999999999\r\n\r\n") == 413
