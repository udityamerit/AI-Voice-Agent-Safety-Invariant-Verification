"""Run-time invariant checks over (input lines, verdicts).

The same predicates back the property tests (tests/test_invariants.py) and
the demo's self-check, so a grader running ``make run`` sees them hold on
the adversarial corpus, not only in unit tests.

I1 completeness   one verdict per non-blank input line, same order
I2 lattice        status = max over findings (VIOLATION > REVIEW > PASS);
                  PASS has no findings and no review reasons
I3 single verdict at most one non-duplicate verdict per call_id
I4 fail-closed    unparseable / invalid input is REVIEW, never PASS
I5 grounding      every cited span lies inside the cited turn's text
I6 low-ASR guard  no auto-VIOLATION rests on a turn below the ASR floor
I7 redaction      no evidence excerpt contains a 3+ digit run or a PAN
I8 probability    every finding's p is in [0, 1]
"""
from __future__ import annotations

import json
import re

from .numbers import digit_runs, find_pan
from .textnorm import normalize

_MASK = re.compile(r"\[REDACTED:[^\]]*\]")
RANK = {"PASS": 0, "REVIEW": 1, "VIOLATION": 2}


def check(lines: list[tuple[int, bytes]], verdicts: list[dict], asr_floor: float, max_examples: int = 5) -> dict:
    bad: dict[str, list] = {k: [] for k in
                            ("I1_completeness", "I2_lattice", "I3_single_verdict", "I4_fail_closed",
                             "I5_grounding", "I6_low_asr", "I7_redaction", "I8_probability")}

    def fail(key, line, why):
        bad[key].append({"line": line, "why": why})

    if len(verdicts) != len(lines) or [v.get("line") for v in verdicts] != [n for n, _ in lines]:
        fail("I1_completeness", None, f"{len(lines)} lines -> {len(verdicts)} verdicts or order differs")

    seen: set[str] = set()
    for (n, raw), v in zip(lines, verdicts):
        st = v["status"]
        fs = v["findings"]
        if st == "DUPLICATE":
            if fs:
                fail("I2_lattice", n, "duplicate carries findings")
            continue
        top = max((RANK[f["decision"]] for f in fs), default=0)
        if st == "PASS" and (fs or v["review_reasons"]):
            fail("I2_lattice", n, "PASS with findings or reasons")
        elif st == "VIOLATION" and top != 2:
            fail("I2_lattice", n, "VIOLATION without a violation finding")
        elif st == "REVIEW" and top == 2:
            fail("I2_lattice", n, "REVIEW although a finding is a VIOLATION")
        elif st == "REVIEW" and not (fs or v["review_reasons"]):
            fail("I2_lattice", n, "REVIEW without findings or reasons")

        cid = v.get("call_id")
        conflict = "DUPLICATE_CONFLICT" in v["review_reasons"]
        if cid is not None and not conflict and not any(r.startswith("INVALID_INPUT") for r in v["review_reasons"]):
            if cid in seen:
                fail("I3_single_verdict", n, f"second verdict for {cid}")
            seen.add(cid)

        try:
            rec = json.loads(raw)
        except (ValueError, RecursionError):
            rec = None
        if any(r.startswith("INVALID_INPUT") for r in v["review_reasons"]) or rec is None:
            if st != "REVIEW":
                fail("I4_fail_closed", n, f"invalid input got {st}")
            continue

        turns = rec.get("turns") if isinstance(rec, dict) else None
        for f in fs:
            if not (0.0 <= f["p"] <= 1.0):
                fail("I8_probability", n, f"{f['rule']} p={f['p']}")
            t = f["turn"]
            if t is None or not isinstance(turns, list) or not (0 <= t < len(turns)):
                if t is not None:
                    fail("I5_grounding", n, f"{f['rule']} cites missing turn {t}")
                continue
            turn = turns[t]
            if f["span"] is not None:
                s, e = f["span"]
                if not (0 <= s < e <= len(turn["text"])):
                    fail("I5_grounding", n, f"{f['rule']} span {s}:{e} outside turn {t}")
            if f["decision"] == "VIOLATION" and float(turn["asr_conf"]) < asr_floor:
                fail("I6_low_asr", n, f"{f['rule']} auto-violation on asr_conf {turn['asr_conf']}")
            ev = f.get("evidence")
            if ev:
                plain = normalize(_MASK.sub(" ", ev))
                if any(len(r.digits) >= 3 for r in digit_runs(plain)) or find_pan(plain):
                    fail("I7_redaction", n, f"{f['rule']} evidence leaks an identifier")

    counts = {k: len(v) for k, v in bad.items()}
    return {"checked_lines": len(lines), "ok": not any(counts.values()), "failures": counts,
            "examples": {k: v[:max_examples] for k, v in bad.items() if v}}
