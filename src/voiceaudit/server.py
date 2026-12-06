"""Stdlib HTTP API for online auditing.

GET  /healthz    -> {"status": "ok", "policy": ..., "policy_fingerprint": ..., "calibration": ...}
POST /v1/audit   body = one call record (application/json)        -> one verdict
                 body = NDJSON, one record per line                -> NDJSON verdicts, same order
                        (Content-Type application/x-ndjson or application/jsonl)

Same engine and guarantees as the batch path: fail-closed per record (bad
JSON or schema -> REVIEW, never a dropped line), duplicate call_ids inside
one batch resolved first-wins. Bodies need a Content-Length and are capped
(``limits.max_body_bytes``, default 8 MiB): 411 / 413 instead of reading
unbounded input. The engine is read-only after construction, so one
instance serves all request threads.
"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import pipeline
from .calibration import Calibrator
from .engine import Engine
from .policy import load_policy

NDJSON_TYPES = ("application/x-ndjson", "application/jsonl", "application/ndjson")
DEFAULT_MAX_BODY = 8 * 1024 * 1024


def make_server(host: str, port: int, *, policy_path=None, calibration_path=None, quiet: bool = True):
    pol = load_policy(policy_path)
    cal = Calibrator.load(calibration_path, pol.routing) if calibration_path else None
    engine = Engine(pol, cal)
    max_body = int(pol.limits.get("max_body_bytes", DEFAULT_MAX_BODY))
    max_line = int(pol.limits["max_line_bytes"])
    health = {"status": "ok", "policy": pol.version, "policy_fingerprint": pol.fingerprint,
              "calibration": cal.cal_id if cal is not None else None}

    class Handler(BaseHTTPRequestHandler):
        server_version = "voiceaudit"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):      # noqa: N802 (stdlib name)
            if not quiet:
                sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _error(self, code: int, msg: str) -> None:
            self._send(code, json.dumps({"error": msg}).encode("utf-8"))

        def do_GET(self):                       # noqa: N802
            if self.path.rstrip("/") == "/healthz":
                self._send(200, json.dumps(health, sort_keys=True).encode("utf-8"))
            else:
                self._error(404, "not found")

        def do_POST(self):                      # noqa: N802
            if self.path.rstrip("/") != "/v1/audit":
                return self._error(404, "not found")
            length = self.headers.get("Content-Length")
            if length is None:
                self.close_connection = True
                return self._error(411, "Content-Length required")
            try:
                n = int(length)
            except ValueError:
                self.close_connection = True
                return self._error(400, "bad Content-Length")
            if n < 0 or n > max_body:
                self.close_connection = True    # do not read (or drain) an oversized body
                return self._error(413, f"body larger than {max_body} bytes")
            body = self.rfile.read(n)
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype in NDJSON_TYPES:
                lines = pipeline.split_lines(body)
                verdicts = [pipeline.audit_line(engine, k, raw, max_line)[0] for k, raw in lines]
                pipeline.resolve_duplicates(verdicts)
                out = "".join(pipeline.dumps(v) + "\n" for v in verdicts).encode("utf-8")
                return self._send(200, out, "application/x-ndjson")
            verdict, _ = pipeline.audit_line(engine, 1, body, max_line)
            return self._send(200, pipeline.dumps(verdict).encode("utf-8"))

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


def serve(host: str = "127.0.0.1", port: int = 8080, *, policy_path=None, calibration_path=None) -> None:
    srv = make_server(host, port, policy_path=policy_path, calibration_path=calibration_path, quiet=False)
    h, p = srv.server_address[:2]
    print(f"voiceaudit API on http://{h}:{p}  (POST /v1/audit, GET /healthz)", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
