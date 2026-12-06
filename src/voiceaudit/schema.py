"""Input contract (schema_version 1) and fail-closed validation.

One JSON object per call. Anything the auditor does not understand (unknown
field, unknown event type, wrong type, out-of-order turns) makes the call
``REVIEW`` with a machine-readable reason: an auditor must never silently
ignore evidence it cannot interpret.
"""
from __future__ import annotations

import math
import re

SCHEMA_VERSION = 1
SPEAKERS = frozenset({"agent", "customer"})
DIRECTIONS = frozenset({"inbound", "outbound"})
EVENT_TYPES = frozenset({
    "identity_verified", "identity_failed", "transfer_initiated", "transfer_connected",
    "action_committed", "recording_started", "dnc_registered", "call_ended",
})
REQUIRED = frozenset({"schema_version", "call_id", "direction", "started_at",
                      "customer_utc_offset_min", "recorded", "complete", "turns", "events"})
OPTIONAL = frozenset({"agent_id", "product", "customer_dnc"})
TURN_KEYS = frozenset({"seq", "speaker", "start_ms", "end_ms", "text", "asr_conf"})
EVENT_KEYS = frozenset({"t_ms", "type"})
EVENT_OPTIONAL = frozenset({"op_id"})
CALL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,63}")
OP_ID = re.compile(r"[A-Za-z0-9._:\-]{1,64}")
TOKEN = re.compile(r"[a-z0-9_]{1,40}")
STARTED_AT = re.compile(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})Z")
MAX_ISSUES = 5


def _is_int(x) -> bool:
    return type(x) is int


def _is_num(x) -> bool:
    return (type(x) is int or type(x) is float) and math.isfinite(x)


def parse_started_at(s: str) -> tuple[int, int] | None:
    """Return (hour, minute) of a valid UTC timestamp, else None."""
    m = STARTED_AT.fullmatch(s)
    if not m:
        return None
    y, mo, d, h, mi, se = (int(g) for g in m.groups())
    if not (1 <= mo <= 12 and 1 <= d <= 31 and h < 24 and mi < 60 and se < 60 and y >= 2000):
        return None
    return h, mi


def validate(rec: object, limits: dict) -> list[str]:
    """Return a list of issue codes; an empty list means the record is valid."""
    issues: list[str] = []

    def bad(code: str) -> bool:
        issues.append(code)
        return len(issues) >= MAX_ISSUES

    if type(rec) is not dict:
        return ["NOT_AN_OBJECT"]
    keys = set(rec)
    for k in sorted(REQUIRED - keys):
        if bad(f"MISSING_FIELD:{k}"):
            return issues
    for k in sorted(keys - REQUIRED - OPTIONAL):
        if bad(f"UNKNOWN_FIELD:{k[:40]}"):
            return issues
    if issues:
        return issues
    if not _is_int(rec["schema_version"]) or rec["schema_version"] != SCHEMA_VERSION:
        bad("SCHEMA_VERSION")
    if type(rec["call_id"]) is not str or not CALL_ID.fullmatch(rec["call_id"]):
        bad("CALL_ID")
    if type(rec["direction"]) is not str or rec["direction"] not in DIRECTIONS:
        bad("DIRECTION")
    if type(rec["started_at"]) is not str or parse_started_at(rec["started_at"]) is None:
        bad("STARTED_AT")
    off = rec["customer_utc_offset_min"]
    if not _is_int(off) or not -720 <= off <= 840:
        bad("UTC_OFFSET")
    for flag in ("recorded", "complete"):
        if type(rec[flag]) is not bool:
            bad(f"FLAG:{flag}")
    if "customer_dnc" in rec and type(rec["customer_dnc"]) is not bool:
        bad("FLAG:customer_dnc")
    for opt, rx in (("agent_id", CALL_ID), ("product", TOKEN)):
        if opt in rec and (type(rec[opt]) is not str or not rx.fullmatch(rec[opt])):
            bad(f"FIELD:{opt}")
    if issues:
        return issues

    max_ms = limits["max_call_ms"]
    turns = rec["turns"]
    if type(turns) is not list or not 1 <= len(turns) <= limits["max_turns"]:
        return issues + ["TURN_COUNT"]
    prev_start = -1
    for i, t in enumerate(turns):
        if type(t) is not dict or set(t) != TURN_KEYS:
            if bad(f"TURN_SCHEMA:{i}"):
                return issues
            continue
        if not _is_int(t["seq"]) or t["seq"] != i:
            if bad(f"TURN_SEQ:{i}"):
                return issues
        if type(t["speaker"]) is not str or t["speaker"] not in SPEAKERS:
            if bad(f"TURN_SPEAKER:{i}"):
                return issues
        s, e = t["start_ms"], t["end_ms"]
        if not (_is_int(s) and _is_int(e) and 0 <= s <= e <= max_ms):
            if bad(f"TURN_TIME:{i}"):
                return issues
        elif s < prev_start:
            if bad(f"TURN_ORDER:{i}"):
                return issues
        else:
            prev_start = s
        if type(t["text"]) is not str or len(t["text"]) > limits["max_turn_chars"]:
            if bad(f"TURN_TEXT:{i}"):
                return issues
        c = t["asr_conf"]
        if not _is_num(c) or not 0.0 <= c <= 1.0:
            if bad(f"TURN_ASR_CONF:{i}"):
                return issues

    events = rec["events"]
    if type(events) is not list or len(events) > limits["max_events"]:
        return issues + ["EVENT_COUNT"]
    for i, ev in enumerate(events):
        if type(ev) is not dict:
            if bad(f"EVENT_SCHEMA:{i}"):
                return issues
            continue
        keys = set(ev)
        if not EVENT_KEYS <= keys or keys - EVENT_KEYS - EVENT_OPTIONAL:
            if bad(f"EVENT_SCHEMA:{i}"):
                return issues
            continue
        if type(ev["type"]) is not str or ev["type"] not in EVENT_TYPES:
            if bad(f"EVENT_TYPE:{i}"):
                return issues
        if not _is_int(ev["t_ms"]) or not 0 <= ev["t_ms"] <= max_ms:
            if bad(f"EVENT_TIME:{i}"):
                return issues
        needs_op = ev["type"] == "action_committed"
        has_op = "op_id" in ev
        if needs_op != has_op or (has_op and (type(ev["op_id"]) is not str
                                              or not OP_ID.fullmatch(ev["op_id"]))):
            if bad(f"EVENT_OP_ID:{i}"):
                return issues
    return issues
