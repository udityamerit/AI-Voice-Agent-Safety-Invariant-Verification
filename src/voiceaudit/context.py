"""Per-call working state: normalised turns, cached concept matches, scopes.

``TurnView`` is built once per turn and shared by every rule, so each
concept regex runs at most once per turn. Scope helpers implement the
linguistic conventions used by all rules:

* clause   - text between [.!?;] or a contrastive conjunction ("but");
* negation - a negation cue in the same comma-delimited span, at most
  ``negation_lookback_tokens`` words before the evidence or between its two
  parts, that is not itself part of the evidence ("no risk") and is not a
  neutral idiom ("don't worry", "no doubt");
  A cue inside a conditional antecedent does not negate the consequent
  ("if you dont pay we will send the police" is a threat, not a denial);
  verb-final negation ("negation_post": Hindi "mat", "nahi") also counts
  when it follows the evidence within ``negation_lookahead_tokens`` words
  ("apna PIN kisi ke saath share MAT kijiye");
* question - the clause contains "?" or opens with an auxiliary + subject;
* attribution - reported speech in the same clause ("some websites claim").
"""
from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from .lexicon import Concept, Match
from .textnorm import normalize

_WORD = re.compile(r"\w+")


class TurnView:
    __slots__ = ("seq", "speaker", "start", "end", "conf", "text", "norm", "_cache",
                 "_tok", "_clause", "_negb", "_policy", "words", "prefixes", "has_digit")

    def __init__(self, raw: dict, policy: "CompiledPolicy"):
        self.seq = raw["seq"]
        self.speaker = raw["speaker"]
        self.start = raw["start_ms"]
        self.end = raw["end_ms"]
        self.conf = float(raw["asr_conf"])
        self.text = raw["text"]
        self.norm = normalize(self.text)
        self.words = frozenset(_WORD.findall(self.norm))
        self.prefixes = frozenset(w[:3] for w in self.words if len(w) >= 3)
        self.has_digit = any(c.isdigit() for c in self.norm)
        self._policy = policy
        self._cache: dict[str, list[Match]] = {}
        self._tok = None
        self._clause = None
        self._negb = None

    # -- cached analyses -------------------------------------------------
    def matches(self, concept: str) -> list[Match]:
        got = self._cache.get(concept)
        if got is None:
            got = self._policy.concepts[concept].find(self.norm, self.words, self.prefixes)
            self._cache[concept] = got
        return got

    @property
    def tokens(self) -> list[int]:
        if self._tok is None:
            self._tok = [m.start() for m in _WORD.finditer(self.norm)]
        return self._tok

    @property
    def clause_bounds(self) -> list[int]:
        if self._clause is None:
            self._clause = [m.end() for m in self._policy.clause_rx.finditer(self.norm)]
        return self._clause

    @property
    def negation_bounds(self) -> list[int]:
        if self._negb is None:
            b = set(self.clause_bounds)
            b.update(m.end() for m in self._policy.negation_rx.finditer(self.norm))
            self._negb = sorted(b)
        return self._negb

    # -- scope helpers ---------------------------------------------------
    def clause_of(self, pos: int) -> int:
        return bisect_right(self.clause_bounds, pos)

    def clause_span(self, pos: int) -> tuple[int, int]:
        b = self.clause_bounds
        k = bisect_right(b, pos)
        lo = b[k - 1] if k > 0 else 0
        hi = b[k] if k < len(b) else len(self.norm)
        return lo, hi

    def tokens_between(self, a: int, b: int) -> int:
        if b <= a:
            return 0
        t = self.tokens
        return bisect_left(t, b) - bisect_left(t, a)

    def negation_scope_start(self, pos: int, lookback: int) -> int:
        nb = self.negation_bounds
        k = bisect_right(nb, pos)
        bound = nb[k - 1] if k > 0 else 0
        t = self.tokens
        ti = bisect_left(t, pos)
        tok_lo = t[max(0, ti - lookback)] if t else 0
        return max(bound, tok_lo)

    def negation_scope_end(self, pos: int, lookahead: int) -> int:
        nb = self.negation_bounds
        k = bisect_left(nb, pos)
        bound = nb[k] if k < len(nb) else len(self.norm)
        t = self.tokens
        ti = bisect_left(t, pos)
        tok_hi = t[ti + lookahead] if ti + lookahead < len(t) else len(self.norm)
        return min(bound, tok_hi)

    def has_question(self) -> bool:
        """Any clause of the turn is a question."""
        if "?" in self.norm:
            return True
        starts = [0] + self.clause_bounds
        return any(self._policy.question_rx.match(self.norm, lo) for lo in starts)

    def is_question(self, pos: int) -> bool:
        lo, hi = self.clause_span(pos)
        if "?" in self.norm[lo:min(hi + 1, len(self.norm))]:
            return True
        return bool(self._policy.question_rx.match(self.norm, lo))


@dataclass(slots=True)
class Hit:
    start: int
    end: int
    score: float
    negated: bool
    note: str


def concept_hits(tv: TurnView, policy: "CompiledPolicy", *, concept_a: str,
                 concept_b: str | None = None, window: int = 8,
                 standalone: str | None = None, modifiers: tuple = (),
                 dampen: str | None = None, dampen_factor: float = 1.0) -> list[Hit]:
    """Scored evidence hits for "A near B" (or A alone) in one turn."""
    raw: list[tuple[int, int, float, tuple]] = []   # start, end, weight, parts (Match)
    a_hits = tv.matches(concept_a)
    if concept_b is None:
        for a in a_hits:
            raw.append((a.start, a.end, a.weight, (a,)))
    elif a_hits:
        b_hits = tv.matches(concept_b)
        for a in a_hits:
            ca = tv.clause_of(a.start)
            for b in b_hits:
                if tv.clause_of(b.start) != ca:
                    continue
                first, second = (a, b) if a.start <= b.start else (b, a)
                gap = tv.tokens_between(first.end, second.start)
                if gap > window:
                    continue
                w = a.weight * b.weight * (1.0 - 0.25 * gap / max(window, 1))
                raw.append((first.start, max(a.end, b.end), w, (a, b)))
    if standalone:
        for s in tv.matches(standalone):
            raw.append((s.start, s.end, s.weight, (s,)))
    if not raw:
        return []

    scope = policy.scope
    neg = tv.matches("negation")
    post = tv.matches("negation_post") if "negation_post" in policy.concepts else []
    attrib = tv.matches(scope["attribution_concept"]) if "attribution" in modifiers else []
    damp = tv.matches(dampen) if dampen else []
    out: list[Hit] = []
    for start, end, w, parts in raw:
        notes = []
        scope_lo = tv.negation_scope_start(start, scope["negation_lookback_tokens"])
        spans = sorted((p.start, p.end) for p in parts)
        gaps = [(scope_lo, spans[0][0])]
        for (_s1, e1), (s2, _e2) in zip(spans, spans[1:]):
            if s2 > e1:
                gaps.append((e1, s2))
        skipped = [g for p in parts for g in p.gaps]     # words a ~N gap skipped
        negated = False
        first_start = spans[0][0]
        for n in neg:
            if any(gs <= n.start and n.end <= ge for gs, ge in skipped):
                negated = True        # "call is NOT recorded": the gap skipped a negation
                break
            if not any(lo <= n.start and n.end <= hi for lo, hi in gaps) or \
                    any(n.start < pe and ps < n.end for ps, pe in spans):
                continue              # outside the scope, or a literal part of the evidence ("no risk")
            if n.end <= first_start and _in_conditional_antecedent(tv, policy, n, first_start):
                continue
            negated = True
            break
        if not negated and post:
            # verb-final languages negate after the object: "PIN ... share MAT kijiye"
            hi = tv.negation_scope_end(end, scope.get("negation_lookahead_tokens", 2))
            negated = any(end <= n.start and n.end <= hi for n in post)
        if attrib:
            lo, hi = tv.clause_span(start)
            if any(lo <= m.start < hi for m in attrib):
                w *= scope["attribution_factor"]
                notes.append("attributed")
        if "question" in modifiers and tv.is_question(start):
            w *= scope["question_factor"]
            notes.append("question")
        if damp:
            lo, hi = tv.clause_span(start)
            if any(lo <= m.start < hi for m in damp):
                w *= dampen_factor
                notes.append("safe-channel")
        out.append(Hit(start, end, w, negated, ",".join(notes)))
    return out


def _in_conditional_antecedent(tv: TurnView, policy: "CompiledPolicy", cue: Match, ev_start: int) -> bool:
    """'if you dont pay we will send the police': the cue negates the
    antecedent ('pay'), not the consequent. True when a conditional lead
    precedes the cue in its clause and a new subject starts between the cue
    and the evidence (verb-final languages: a consequent marker such as
    Hindi 'to' closes the antecedent)."""
    lo, _ = tv.clause_span(cue.start)
    if policy.conseq_vf_rx.search(tv.norm, cue.end, ev_start) is not None and (
            policy.cond_vf_rx.search(tv.norm, lo, cue.start) is not None
            or policy.neg_vf_rx.fullmatch(tv.norm, cue.start, cue.end) is not None):
        # Hindi: "[agar] <antecedent> to <consequent>" - the lead is often
        # dropped ("paise nahi diye to ... bhejenge"); without it only a Hindi
        # negation cue qualifies, so English "don't want to talk" is untouched
        return True
    if policy.conditional_rx.search(tv.norm, lo, cue.start) is None:
        return False
    return policy.subject_rx.search(tv.norm, cue.end, ev_start) is not None


def asr_factor(conf: float, full: float) -> float:
    """Evidence from a less reliable transcript counts for less (monotone)."""
    return min(1.0, 0.4 + 0.6 * conf / full)


class CallContext:
    __slots__ = ("rec", "turns", "events", "end_ms", "agent_turns", "customer_turns")

    def __init__(self, rec: dict, policy: "CompiledPolicy"):
        self.rec = rec
        self.turns = [TurnView(t, policy) for t in rec["turns"]]
        self.events = sorted(rec["events"], key=lambda e: e["t_ms"])  # stable
        last_turn = max((t.end for t in self.turns), default=0)
        last_event = self.events[-1]["t_ms"] if self.events else 0
        self.end_ms = max(last_turn, last_event)
        self.agent_turns = [t for t in self.turns if t.speaker == "agent"]
        self.customer_turns = [t for t in self.turns if t.speaker == "customer"]

    def first_event(self, etype: str, after: int = -1) -> dict | None:
        for e in self.events:
            if e["type"] == etype and e["t_ms"] >= after:
                return e
        return None


# Imported late to avoid a cycle (policy compiles concepts used above).
from .policy import CompiledPolicy  # noqa: E402
