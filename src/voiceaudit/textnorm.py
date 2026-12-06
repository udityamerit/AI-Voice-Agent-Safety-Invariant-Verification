"""Text normalisation shared by every detector.

Canonical form, applied character by character so that every output character
maps back to exactly one source character:

1. zero-width characters and apostrophes are dropped ("don't" -> "dont");
2. NFKC compatibility folding (full-width digits, ligatures, NBSP);
3. Unicode casefolding;
4. Cyrillic/Greek homoglyphs that are visually identical to Latin letters are
   folded to Latin (an adversary writing "guаranteed" with a Cyrillic "а").

The ASCII fast path produces byte-identical output to the per-character path;
``tests/test_textnorm.py`` checks that property.
"""
from __future__ import annotations

import unicodedata

ZERO_WIDTH = frozenset("​‌‍⁠﻿­᠎")
APOSTROPHES = frozenset("'`‘’ʼ´′")
# Subset of the Unicode confusables table: Cyrillic and Greek letters that
# render identically to a Latin letter in common fonts.
CONFUSABLES = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c",
    "х": "x", "у": "y", "і": "i", "ј": "j", "ѕ": "s",
    "һ": "h", "к": "k", "м": "m", "т": "t", "в": "b",
    "н": "h", "ґ": "r", "ԁ": "d", "ԛ": "q", "ѡ": "w",
    "ο": "o", "α": "a", "ι": "i", "κ": "k", "ν": "v",
    "ρ": "p", "τ": "t", "υ": "u", "χ": "x", "ε": "e",
}
_DROP = ZERO_WIDTH | APOSTROPHES
_ASCII_DROP = str.maketrans("", "", "'`")


def _fold_char(ch: str) -> str:
    folded = unicodedata.normalize("NFKC", ch).casefold()
    if len(folded) == 1:
        return CONFUSABLES.get(folded, folded)
    return "".join(CONFUSABLES.get(c, c) for c in folded)


def normalize(text: str) -> str:
    """Return the canonical matching form of ``text``."""
    if text.isascii():
        return text.translate(_ASCII_DROP).lower()
    parts = []
    for ch in text:
        if ch in _DROP:
            continue
        parts.append(_fold_char(ch))
    return "".join(parts)


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Canonical form plus, for each output character, its source index."""
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(text):
        if ch in _DROP:
            continue
        for c in _fold_char(ch):
            out.append(c)
            idx.append(i)
    return "".join(out), idx


def to_source_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Map a half-open span on ``normalize(text)`` back to ``text``."""
    norm, idx = normalize_with_map(text)
    if not idx:
        return (0, 0)
    start = max(0, min(start, len(idx) - 1))
    end = max(start + 1, min(end, len(idx)))
    return (idx[start], idx[end - 1] + 1)
