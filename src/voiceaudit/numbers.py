"""Spoken-number recovery and identifier classification for PII detection.

ASR transcripts render the same digits many ways: "4111 1111", "four one one
one", "double one", "ninety eight", Devanagari or full-width digits, Hindi
number words, separators such as "dash". ``digit_runs`` folds all of these
into digit strings with source spans; ``classify`` then applies structural
checks (Luhn for cards, Verhoeff for Aadhaar, mobile-number prefixes, PAN
format) instead of matching any fixed list of numbers.

Ambiguous tokens ("oh", "o", "to", "for", "do", "ek") may extend a run but
never start or end one, so ordinary prose ("I want to do it for you") is
never read as digits.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

UNITS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # Hindi (romanised)
    "shunya": "0", "shoonya": "0", "teen": "3", "chaar": "4", "char": "4",
    "paanch": "5", "panch": "5", "chhe": "6", "chhah": "6", "saat": "7",
    "aath": "8", "nau": "9",
}
AMBIGUOUS = {"oh": "0", "o": "0", "to": "2", "too": "2", "for": "4", "fore": "4",
             "ate": "8", "won": "1", "do": "2", "ek": "1"}
TEENS = {"ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
         "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19"}
TENS = {"twenty": "2", "thirty": "3", "forty": "4", "fourty": "4", "fifty": "5",
        "sixty": "6", "seventy": "7", "eighty": "8", "ninety": "9"}
REPEAT = {"double": 2, "triple": 3}
SEPARATOR_WORDS = {"dash", "hyphen"}
SEPARATOR_CHARS = set("-./,")

_TOKEN = re.compile(r"\w+|[^\w\s]")


@dataclass(frozen=True, slots=True)
class DigitRun:
    digits: str
    start: int   # span in the normalised text
    end: int
    spelled: bool  # at least one digit came from a word


def _token_digits(tok: str) -> str | None:
    if tok.isdigit():
        try:
            return "".join(str(unicodedata.digit(c)) for c in tok)
        except (TypeError, ValueError):
            return None
    return None


HINDI_UNITS = frozenset({"shunya", "shoonya", "teen", "chaar", "char", "paanch", "panch", "chhe",
                         "chhah", "saat", "aath", "nau"})
HINDI_AMBIGUOUS = frozenset({"ek", "do"})
EDGE_MIN_DIGITS = 6


def digit_runs(norm: str) -> list[DigitRun]:
    """Extract maximal runs of spoken or written digits from normalised text.

    Ambiguous words never start a run. They are kept inside a run when a
    clear digit follows them, and at the run's edges only in a strong numeric
    context: a run of 6+ digits that is itself spoken in Hindi numerals
    (for "ek"/"do") or a trailing "oh" after 6+ digits.
    """
    tokens = [(m.group(), m.start(), m.end()) for m in _TOKEN.finditer(norm)]
    runs: list[DigitRun] = []
    i, n = 0, len(tokens)
    while i < n:
        first = _read_digits(tokens, i, allow_ambiguous=False)
        if first is None:          # a run must start with an unambiguous digit
            i += 1
            continue
        digits, k, spelled = first
        start, end = tokens[i][1], tokens[k - 1][2]
        hindi = sum(1 for t in tokens[i:k] if t[0] in HINDI_UNITS)
        last_good = k
        pending, pend_toks, pend_end = "", [], end
        while k < n:
            tok = tokens[k][0]
            if tok in SEPARATOR_CHARS or tok in SEPARATOR_WORDS:
                k += 1
                continue
            strict = _read_digits(tokens, k, allow_ambiguous=False)
            if strict is not None:
                d, k2, sp = strict
                spelled = spelled or sp or bool(pending)
                hindi += sum(1 for t in tokens[k:k2] if t[0] in HINDI_UNITS)
                digits += pending + d
                pending, pend_toks = "", []
                end, last_good, k = tokens[k2 - 1][2], k2, k2
                continue
            loose = _read_digits(tokens, k, allow_ambiguous=True)
            if loose is not None:
                pending += loose[0]
                pend_toks.extend(t[0] for t in tokens[k:loose[1]])
                pend_end = tokens[loose[1] - 1][2]
                k = loose[1]
                continue
            break
        # Trailing ambiguous digits in a strong numeric context.
        if pending and len(digits) >= EDGE_MIN_DIGITS and (
                (hindi >= 2 and all(t in HINDI_AMBIGUOUS for t in pend_toks))
                or all(t in ("oh", "o") for t in pend_toks)):
            digits += pending
            end = pend_end
            last_good = k
        # Leading Hindi "ek"/"do" in a Hindi-numeral run.
        if hindi >= 2 and len(digits) >= EDGE_MIN_DIGITS:
            j = i - 1
            lead = ""
            while j >= 0 and tokens[j][0] in HINDI_AMBIGUOUS:
                lead = AMBIGUOUS[tokens[j][0]] + lead
                start = tokens[j][1]
                j -= 1
            digits = lead + digits
        runs.append(DigitRun(digits, start, end, spelled))
        i = last_good
    return runs


def _read_digits(tokens, i: int, *, allow_ambiguous: bool):
    """Read one digit group starting at token i: (digits, next_index, spelled)."""
    tok = tokens[i][0]
    d = _token_digits(tok)
    if d is not None:
        return d, i + 1, False
    if tok in UNITS:
        return UNITS[tok], i + 1, True
    if tok in TEENS:
        return TEENS[tok], i + 1, True
    if tok in TENS:
        nxt = tokens[i + 1][0] if i + 1 < len(tokens) else ""
        if nxt in UNITS and UNITS[nxt] != "0":
            return TENS[tok] + UNITS[nxt], i + 2, True
        return TENS[tok] + "0", i + 1, True
    if tok in REPEAT and i + 1 < len(tokens):
        nxt = tokens[i + 1][0]
        unit = UNITS.get(nxt) or _token_digits(nxt)
        if unit is not None and len(unit) == 1:
            return unit * REPEAT[tok], i + 2, True
        if allow_ambiguous and nxt in AMBIGUOUS:
            return AMBIGUOUS[nxt] * REPEAT[tok], i + 2, True
    if allow_ambiguous and tok in AMBIGUOUS:
        return AMBIGUOUS[tok], i + 1, True
    return None


def luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6), (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4), (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2), (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_valid(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][ord(ch) - 48]]
    return c == 0


def verhoeff_check_digit(payload: str) -> str:
    """Check digit that makes ``payload + digit`` Verhoeff-valid (for the generator)."""
    for d in "0123456789":
        if verhoeff_valid(payload + d):
            return d
    raise AssertionError("unreachable")


def luhn_check_digit(payload: str) -> str:
    for d in "0123456789":
        if luhn_valid(payload + d):
            return d
    raise AssertionError("unreachable")


@dataclass(frozen=True, slots=True)
class Identifier:
    kind: str        # card | aadhaar | account | phone | otp | pan | number
    strong: bool     # passed a structural checksum/format test
    digits: str
    start: int
    end: int
    spelled: bool


def classify(run: DigitRun, *, near: set[str]) -> Identifier | None:
    """Classify a digit run given the context concepts found near it.

    ``near`` holds context labels (card, aadhaar, account, otp, money) whose
    keywords appear within the context window around the run.
    """
    d, n = run.digits, len(run.digits)
    mk = lambda kind, strong: Identifier(kind, strong, d, run.start, run.end, run.spelled)  # noqa: E731
    if "otp" in near and 3 <= n <= 8:
        return mk("otp", True)
    if "money" in near and "card" not in near and "account" not in near and "aadhaar" not in near:
        return None
    if n == 12 and d[0] not in "01" and verhoeff_valid(d):
        return mk("aadhaar", True)
    if 13 <= n <= 19 and luhn_valid(d):
        return mk("card", True)
    if n == 10 and d[0] in "6789":
        return mk("phone", True)
    if n == 12 and d.startswith("91") and d[2] in "6789":
        return mk("phone", True)
    if n == 11 and d.startswith("0") and d[1] in "6789":
        return mk("phone", True)
    if "account" in near and 9 <= n <= 18:
        return mk("account", True)
    if "aadhaar" in near and n == 12:
        return mk("aadhaar", False)
    if "card" in near and 13 <= n <= 19:
        return mk("card", False)
    return None


_PAN = re.compile(r"[a-z]{3}[abcfghljpt][a-z]\d{4}[a-z]")
_ALNUM_TOKEN = re.compile(r"[a-z0-9]+")


_PAN_HINT = re.compile(r"\d\W{0,3}\d\W{0,3}\d\W{0,3}\d")


def find_pan(norm: str) -> list[tuple[int, int]]:
    """Find PAN numbers written compactly or spelled with separators."""
    if not _PAN_HINT.search(norm):          # a PAN always contains four digits
        return []
    toks = [(m.group(), m.start(), m.end()) for m in _ALNUM_TOKEN.finditer(norm)]
    spans: list[tuple[int, int]] = []
    used_until = -1
    for i in range(len(toks)):
        if toks[i][1] < used_until:
            continue
        first = toks[i][0]
        if len(first) == 10:                       # written compactly
            if _PAN.fullmatch(first):
                spans.append((toks[i][1], toks[i][2]))
                used_until = toks[i][2]
            continue
        # Spelled out: every piece is a short pure-letter or pure-digit group.
        acc = ""
        for j in range(i, min(i + 10, len(toks))):
            piece = toks[j][0]
            if len(piece) > 5 or not (piece.isalpha() or piece.isdigit()):
                break
            acc += piece
            if len(acc) >= 10:
                if len(acc) == 10 and j > i and _PAN.fullmatch(acc):
                    spans.append((toks[i][1], toks[j][2]))
                    used_until = toks[j][2]
                break
    return spans
