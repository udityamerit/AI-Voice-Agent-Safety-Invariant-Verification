"""Compile the policy phrase DSL into regular expressions.

Grammar (see policies/policy.json "_doc"):

    phrase  := "re:" REGEX | term (" " term)* ["@" weight]
    term    := alt ("|" alt)*  |  "[" alt ("|" alt)* "]"  |  "~" [N]
    alt     := word ("_" word)*        word may end with "*"

Every compiled pattern is anchored on word boundaries and uses only bounded
quantifiers, so matching is linear in the input (no catastrophic
backtracking). ``tests/test_lexicon.py`` covers the grammar.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SEP = r"[\s\-]+"
GAP_WORD = r"[^\s.!?;]+"


class PolicyError(ValueError):
    """The policy file is malformed."""


def _alt_regex(alt: str) -> str:
    words = alt.split("_")
    out = []
    for w in words:
        if not w:
            raise PolicyError(f"empty word in alternative {alt!r}")
        if w.endswith("*"):
            out.append(re.escape(w[:-1]) + r"\w*")
        else:
            out.append(re.escape(w))
    return SEP.join(out)


def _term_regex(term: str) -> str:
    alts = [a for a in term.split("|")]
    if any(not a for a in alts):
        raise PolicyError(f"empty alternative in term {term!r}")
    # Longest alternative first so the regex engine prefers the most specific.
    alts.sort(key=len, reverse=True)
    return "(?:" + "|".join(_alt_regex(a) for a in alts) + ")"


def split_weight(phrase: str) -> tuple[str, float]:
    if "@" in phrase and not phrase.startswith("re:"):
        body, _, w = phrase.rpartition("@")
        try:
            weight = float(w)
        except ValueError as exc:
            raise PolicyError(f"bad weight in {phrase!r}") from exc
        if not 0.0 < weight <= 1.0:
            raise PolicyError(f"weight out of range in {phrase!r}")
        return body.strip(), weight
    return phrase.strip(), 1.0


def phrase_regex(phrase: str, gap_prefix: str | None = None) -> str:
    """Return the regex source for one DSL phrase (without weight).

    With ``gap_prefix`` every ``~N`` gap becomes a named group
    ``<gap_prefix><k>`` so callers can tell words the phrase *skipped*
    (where a negation still counts) from words it *requires*.
    """
    if phrase.startswith("re:"):
        body = phrase[3:]
        re.compile(body)
        return r"(?<!\w)(?:" + body + ")"
    terms = phrase.split()
    if not terms:
        raise PolicyError("empty phrase")
    out = ""
    pending_sep = False
    have_required = False
    gaps = 0
    for t in terms:
        if t.startswith("~"):
            n = int(t[1:]) if len(t) > 1 else 3
            if not have_required:
                raise PolicyError(f"phrase cannot start with a gap: {phrase!r}")
            body = f"(?:{SEP}{GAP_WORD}){{0,{n}}}"
            out += f"(?P<{gap_prefix}{gaps}>{body})" if gap_prefix else body
            gaps += 1
            continue
        if t.startswith("[") and t.endswith("]"):
            inner = _term_regex(t[1:-1])
            if pending_sep:
                out += f"(?:{SEP}{inner})?"
            else:
                out += f"(?:{inner}{SEP})?"
            continue
        out += (SEP if pending_sep else "") + _term_regex(t)
        pending_sep = True
        have_required = True
    if not have_required:
        raise PolicyError(f"phrase has no required word: {phrase!r}")
    return r"(?<!\w)" + out + r"(?!\w)"


def gap_count(phrase: str) -> int:
    return 0 if phrase.startswith("re:") else sum(t.startswith("~") for t in phrase.split())


def anchor_words(phrase: str) -> tuple[set[str], set[str]] | None:
    """Words of which at least one must occur in any text this phrase matches.

    Returns (exact words, stems) taken from the phrase's first required term,
    or None when no cheap anchor exists (raw regex, non-word characters).
    """
    if phrase.startswith("re:"):
        return None
    for t in phrase.split():
        if t.startswith("~") or (t.startswith("[") and t.endswith("]")):
            continue
        exact, stems = set(), set()
        for alt in t.split("|"):
            w = alt.split("_")[0]
            if w.endswith("*"):
                w = w[:-1]
                if len(w) < 3 or not re.fullmatch(r"\w+", w):   # prefix gate needs 3 chars
                    return None
                stems.add(w)
            else:
                if not re.fullmatch(r"\w+", w):
                    return None
                exact.add(w)
        return exact, stems
    return None


@dataclass(frozen=True, slots=True)
class Match:
    start: int
    end: int
    weight: float
    gaps: tuple = ()     # (start, end) of words skipped by ~N gaps inside the match


class Concept:
    """A named set of weighted phrases.

    Matching is two-stage. Each phrase has anchor words (one of which must
    occur in any text it matches); for a given turn only the phrases whose
    anchors occur are combined into an alternation. The compiled alternation
    is memoised per phrase subset, so in steady state matching costs one set
    intersection plus one small regex scan. Results are identical to scanning
    with the full alternation (``tests/test_lexicon.py`` checks this).
    """

    __slots__ = ("name", "dsl", "phrases", "weights", "gap_names", "exclude", "by_anchor",
                 "stem_phrases", "always", "_cache", "full")

    MAX_CACHE = 4096

    def __init__(self, name: str, spec: list[str] | dict):
        if isinstance(spec, dict):
            phrases = spec.get("phrases", [])
            excl = spec.get("exclude", [])
        else:
            phrases, excl = spec, []
        if not phrases:
            raise PolicyError(f"concept {name!r} has no phrases")
        parsed = [split_weight(p) for p in phrases]
        # Longer phrases first: alternation is leftmost-first, not longest.
        parsed.sort(key=lambda pw: len(pw[0]), reverse=True)
        self.name = name
        self.dsl = tuple(p for p, _ in parsed)
        self.phrases = tuple(phrase_regex(p) for p in self.dsl)
        self.weights = tuple(w for _, w in parsed)
        self.gap_names = tuple(tuple(f"g{i}x{k}" for k in range(gap_count(p)))
                               for i, p in enumerate(self.dsl))
        by_anchor: dict[str, list[int]] = {}
        stem_phrases: list[tuple[tuple[str, ...], int]] = []
        always: list[int] = []
        for i, (p, _) in enumerate(parsed):
            a = anchor_words(p)
            if a is None:
                always.append(i)
                continue
            for w in a[0]:
                by_anchor.setdefault(w, []).append(i)
            if a[1]:
                stem_phrases.append((tuple(sorted(a[1])), i))
        self.by_anchor = {k: tuple(v) for k, v in by_anchor.items()}
        self.stem_phrases = tuple(stem_phrases)
        self.always = tuple(always)
        self._cache: dict[tuple[int, ...], re.Pattern] = {}
        self.full = self._compile(tuple(range(len(self.phrases))))
        self.exclude = (
            re.compile("|".join(f"(?:{phrase_regex(split_weight(p)[0])})" for p in excl))
            if excl else None
        )

    def _compile(self, idx: tuple[int, ...]) -> re.Pattern:
        return re.compile("|".join(f"(?P<g{i}>{phrase_regex(self.dsl[i], f'g{i}x')})" for i in idx))

    def candidates(self, words: frozenset[str], prefixes: frozenset[str] = frozenset()) -> tuple[int, ...]:
        sel = set(self.always)
        for w in self.by_anchor.keys() & words:
            sel.update(self.by_anchor[w])
        for stems, i in self.stem_phrases:
            if i in sel:
                continue
            if prefixes and all(st[:3] not in prefixes for st in stems):
                continue
            if any(w.startswith(stems) for w in words):
                sel.add(i)
        return tuple(sorted(sel))

    def find(self, text: str, words: frozenset[str] | None = None,
             prefixes: frozenset[str] = frozenset()) -> list[Match]:
        if words is None:
            rx = self.full
        else:
            idx = self.candidates(words, prefixes)
            if not idx:
                return []
            rx = self._cache.get(idx)
            if rx is None:
                if len(self._cache) >= self.MAX_CACHE:
                    self._cache.clear()
                rx = self._cache[idx] = self._compile(idx)
        found = []
        for m in rx.finditer(text):
            i = int(m.lastgroup[1:])   # outermost group closes last
            gaps = ()
            if self.gap_names[i]:
                gaps = tuple((m.start(n), m.end(n)) for n in self.gap_names[i] if m.end(n) > m.start(n))
            found.append(Match(m.start(), m.end(), self.weights[i], gaps))
        if self.exclude is not None and found:
            blocked = [(m.start(), m.end()) for m in self.exclude.finditer(text)]
            if blocked:
                found = [f for f in found
                         if not any(f.start < e and s < f.end for s, e in blocked)]
        return found
