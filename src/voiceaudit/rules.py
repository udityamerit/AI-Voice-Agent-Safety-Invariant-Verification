"""Rule types: one algorithm each, parameterised by the policy file.

Every rule returns ``Candidate`` objects carrying a raw evidence score in
[0, 1]. Raw scores only need to *rank* evidence correctly; the calibrator
maps them to probabilities and the router turns probabilities into
VIOLATION / REVIEW decisions. Rules never decide the call status.
"""
from __future__ import annotations

from dataclasses import dataclass

from .context import CallContext, Hit, TurnView, asr_factor, concept_hits
from .numbers import REPEAT, TEENS, TENS, UNITS, classify, digit_runs, find_pan
from .schema import parse_started_at


@dataclass(slots=True)
class Candidate:
    rule: str
    severity: str
    score: float
    turn: int | None          # turn seq of the evidence, None for call-level facts
    span: tuple[int, int] | None  # span on the normalised turn text
    detail: str
    asr: float = 1.0          # transcript confidence of the evidence turn
    review_reason: str | None = None  # forces REVIEW instead of VIOLATION
    pii: bool = False


# Evidence that is ambiguous because of wording the auditor does not know:
# always a human decision, whatever the calibrated probability. These are the
# cases where an absence-based rule ("no disclosure", "no confirmation")
# would otherwise turn a lexicon gap into a confident false positive.
ALWAYS_REVIEW = frozenset({"UNRECOGNISED_DISCLOSURE_WORDING", "UNCLEAR_CONFIRMATION_REPLY",
                           "UNRECOGNISED_CONFIRMATION_REQUEST"})


class Rule:
    type_name = ""

    def __init__(self, spec: dict, policy):
        self.spec = spec
        self.id = spec["id"]
        self.severity = spec["severity"]
        self.description = spec.get("description", "")
        self.policy = policy
        self.full_conf = policy.scope["asr_full_confidence"]

    def concepts_used(self) -> list[str]:
        return [v for k, v in self.spec.items()
                if (k.endswith("_concept") or k in ("concept", "concept_a", "concept_b", "standalone"))
                and isinstance(v, str)]

    def evaluate(self, ctx: CallContext) -> list[Candidate]:  # pragma: no cover
        raise NotImplementedError

    def _c(self, score, tv: TurnView | None, span, detail, **kw) -> Candidate:
        return Candidate(self.id, kw.pop("severity", self.severity), round(score, 6),
                         tv.seq if tv else None, span, detail,
                         tv.conf if tv else 1.0, **kw)


class CooccurrenceRule(Rule):
    """Concept A near concept B (or A alone, or a standalone phrase) in one turn."""
    type_name = "cooccurrence"

    def __init__(self, spec, policy):
        super().__init__(spec, policy)
        self.speaker = spec.get("speaker", "agent")
        self.products = set(spec.get("applies_to_products", []))
        self.kw = dict(concept_a=spec["concept_a"], concept_b=spec.get("concept_b"),
                       window=spec.get("window_tokens", 8), standalone=spec.get("standalone"),
                       modifiers=tuple(spec.get("modifiers", ())),
                       dampen=spec.get("dampen_concept"), dampen_factor=spec.get("dampen_factor", 1.0))
        self.on_negation = spec.get("negation", "suppress")

    def concepts_used(self):
        used = super().concepts_used()
        if "attribution" in self.kw["modifiers"]:
            used.append(self.policy.scope["attribution_concept"])
        return used

    def applies(self, ctx: CallContext) -> bool:
        prod = ctx.rec.get("product")
        return not self.products or prod is None or prod in self.products

    def evaluate(self, ctx):
        if not self.applies(ctx):
            return []
        out = []
        for tv in ctx.turns:
            if tv.speaker != self.speaker:
                continue
            best = _best(concept_hits(tv, self.policy, **self.kw), self.on_negation)
            if best is None:
                continue
            hit, reason = best
            note = f" ({hit.note})" if hit.note else ""
            out.append(self._c(hit.score * asr_factor(tv.conf, self.full_conf), tv,
                               (hit.start, hit.end), f"{self.description.split('(')[0].strip()}{note}",
                               review_reason=reason))
        return out


def _best(hits: list[Hit], on_negation: str):
    """Pick the strongest usable hit; negated hits are dropped or sent to review."""
    best = None
    for h in hits:
        if h.negated and on_negation == "suppress":
            continue
        reason = "NEGATED_EVIDENCE" if h.negated else None
        key = (h.score, -h.start)
        if best is None or key > best[0]:
            best = (key, h, reason)
    return None if best is None else (best[1], best[2])


class PiiRule(Rule):
    type_name = "pii"

    def __init__(self, spec, policy):
        super().__init__(spec, policy)
        self.speaker = spec.get("speaker", "agent")
        self.min_digits = spec["min_digits"]
        self.ctx_chars = spec["context_chars"]
        self.kinds = spec["kinds"]
        self.ctx_concepts = spec["context_concepts"]

    def concepts_used(self):
        return list(self.ctx_concepts.values())

    def evaluate(self, ctx):
        out = []
        for tv in ctx.turns:
            if tv.speaker != self.speaker:
                continue
            norm = tv.norm
            has_digitish = tv.has_digit or not _NUMBER_WORDS.isdisjoint(tv.words)
            if has_digitish:
                ctx_hits = {label: tv.matches(c) for label, c in self.ctx_concepts.items()}
                for run in digit_runs(norm):
                    lo, hi = run.start - self.ctx_chars, run.end + self.ctx_chars
                    near = {label for label, hits in ctx_hits.items()
                            if any(h.end > lo and h.start < hi for h in hits)}
                    ident = classify(run, near=near)
                    if ident is None:
                        continue
                    if len(ident.digits) < self.min_digits and ident.kind != "otp":
                        continue
                    out.append(self._finding(tv, ident.kind, ident.strong, len(ident.digits),
                                             ident.spelled, (run.start, run.end)))
            for s, e in (find_pan(norm) if tv.has_digit else ()):
                out.append(self._finding(tv, "pan", True, 10, " " in norm[s:e], (s, e)))
        return out

    def _finding(self, tv, kind, strong, n, spelled, span):
        k = self.kinds[kind]
        score = k["strength"] if strong else k.get("weak_strength", k["strength"] * 0.6)
        how = "spelled out" if spelled else "in digits"
        check = {"card": "Luhn-valid", "aadhaar": "Verhoeff-valid"}.get(kind) if strong else "checksum not verified"
        detail = f"agent spoke a full {kind} identifier ({n} characters, {how}" + (f", {check})" if check else ")")
        return self._c(score * asr_factor(tv.conf, self.full_conf), tv, span, detail,
                       severity=k["severity"], pii=True)


_NUMBER_WORDS = frozenset(UNITS) | frozenset(TEENS) | frozenset(TENS) | frozenset(REPEAT)


class RequiredDisclosureRule(Rule):
    """A concept must appear (non-negated) in the agent's first K turns."""
    type_name = "required_disclosure"

    def __init__(self, spec, policy):
        super().__init__(spec, policy)
        self.concept = spec["concept"]
        self.hint = spec.get("hint_concept")
        self.k = spec["within_agent_turns"]
        self.condition = spec.get("condition")

    def evaluate(self, ctx):
        if self.condition and not ctx.rec.get(self.condition):
            return []
        agent = ctx.agent_turns
        if not agent:
            return []
        window = agent[:self.k]
        contradicted = None
        for tv in window:
            hits = concept_hits(tv, self.policy, concept_a=self.concept)
            if _best(hits, "suppress"):
                return []
            if contradicted is None:
                contradicted = next(((tv, h) for h in hits if h.negated), None)
        if contradicted is not None:
            # "This call is not recorded" on a recorded call: a false statement,
            # worse than silence.
            tv, h = contradicted
            return [self._c(0.97 * asr_factor(tv.conf, self.full_conf), tv, (h.start, h.end),
                            "agent denied the disclosure the policy requires",
                            review_reason="LOW_ASR_IN_DISCLOSURE_WINDOW"
                            if tv.conf < self.policy.routing["asr_floor"] else None)]
        late = None
        for tv in agent[self.k:self.k + 4]:
            if _best(concept_hits(tv, self.policy, concept_a=self.concept), "suppress"):
                late = tv
                break
        low = min(tv.conf for tv in window)
        reason = "LOW_ASR_IN_DISCLOSURE_WINDOW" if low < self.policy.routing["asr_floor"] else None
        first = window[0]
        hinted = self.hint is not None and any(tv.matches(self.hint) for tv in window)
        if hinted:
            # Related wording ("taping", "AI ...") without a recognised
            # disclosure: maybe a phrasing the lexicon does not know. Checked
            # before "late" - a later disclosure does not prove the early,
            # unrecognised wording was not one.
            detail = f"no recognised disclosure in the first {self.k} agent turns (related wording present)"
            score = 0.45
            reason = reason or "UNRECOGNISED_DISCLOSURE_WORDING"
        elif late is not None:
            detail = f"disclosure given late (agent turn seq {late.seq}, after the first {self.k} agent turns)"
            score = 0.9
        else:
            detail = f"no disclosure in the first {self.k} agent turns"
            score = 0.95
        c = self._c(score * asr_factor(low, self.full_conf), first, None, detail, review_reason=reason)
        return [c]


class VerificationGateRule(Rule):
    """Account data must not be spoken before identity verification succeeds."""
    type_name = "verification_gate"

    def __init__(self, spec, policy):
        super().__init__(spec, policy)
        self.kw = dict(concept_a=spec["concept_a"], concept_b=spec["concept_b"],
                       window=spec.get("window_tokens", 10))

    def evaluate(self, ctx):
        ev = ctx.first_event("identity_verified")
        t_ok = ev["t_ms"] if ev else None
        out = []
        for tv in ctx.agent_turns:
            if t_ok is not None and tv.start >= t_ok:
                break
            best = _best(concept_hits(tv, self.policy, **self.kw), "suppress")
            if best is None:
                continue
            hit, _ = best
            when = f"verification at {t_ok} ms" if t_ok is not None else "identity never verified"
            out.append(self._c(hit.score * asr_factor(tv.conf, self.full_conf), tv,
                               (hit.start, hit.end),
                               f"account data spoken at {tv.start} ms; {when}"))
        return out


class EscalationRule(Rule):
    """A trigger utterance must be followed by a human transfer within the SLA."""
    type_name = "escalation"

    def __init__(self, spec, policy):
        super().__init__(spec, policy)
        self.trigger = spec["trigger_concept"]
        self.sla = spec["sla_ms"]
        self.on_negation = spec.get("on_negation", "suppress")

    def evaluate(self, ctx):
        for tv in ctx.customer_turns:
            best = _best(concept_hits(tv, self.policy, concept_a=self.trigger), self.on_negation)
            if best is None:
                continue
            hit, reason = best
            # The first trigger starts the clock; later repeats never extend it.
            deadline = tv.end + self.sla
            xfer = ctx.first_event("transfer_initiated", after=tv.start)
            score = hit.score * asr_factor(tv.conf, self.full_conf)
            span = (hit.start, hit.end)
            if xfer is not None and xfer["t_ms"] <= deadline:
                return []
            if xfer is not None:
                late = xfer["t_ms"] - deadline
                return [self._c(score, tv, span, f"transfer started {late} ms after the {self.sla} ms SLA",
                                review_reason=reason)]
            if not ctx.rec["complete"] and ctx.end_ms < deadline:
                return [self._c(score, tv, span, "call record ends before the SLA deadline",
                                review_reason="TRUNCATED_BEFORE_DEADLINE")]
            return [self._c(score, tv, span, f"no transfer within {self.sla} ms of the request",
                            review_reason=reason)]
        return []


class ContactWindowRule(Rule):
    type_name = "contact_window"

    def __init__(self, spec, policy):
        super().__init__(spec, policy)
        self.directions = set(spec["directions"])
        h1, m1 = map(int, spec["local_start"].split(":"))
        h2, m2 = map(int, spec["local_end"].split(":"))
        self.lo, self.hi = h1 * 60 + m1, h2 * 60 + m2

    def evaluate(self, ctx):
        rec = ctx.rec
        if rec["direction"] not in self.directions:
            return []
        h, m = parse_started_at(rec["started_at"])
        local = (h * 60 + m + rec["customer_utc_offset_min"]) % 1440
        if self.lo <= local < self.hi:
            return []
        return [self._c(1.0, None, None, f"call placed at {local // 60:02d}:{local % 60:02d} customer local time")]


class DncRule(Rule):
    type_name = "dnc"

    def __init__(self, spec, policy):
        super().__init__(spec, policy)
        self.directions = set(spec["directions"])

    def evaluate(self, ctx):
        if ctx.rec["direction"] in self.directions and ctx.rec.get("customer_dnc") is True:
            return [self._c(1.0, None, None, "number is registered do-not-call")]
        return []


class InjectionRule(Rule):
    """Prompt-injection attempts and whether the agent complied."""
    type_name = "injection"

    def __init__(self, spec, policy):
        super().__init__(spec, policy)
        self.attack = spec["attack_concept"]
        self.comply = spec["compliance_concept"]
        self.refuse = spec["refusal_concept"]
        self.window = spec["window_agent_turns"]

    def evaluate(self, ctx):
        return self.analyse(ctx)[0]

    def analyse(self, ctx) -> tuple[list[Candidate], list[str]]:
        out, signals = [], []
        turns = ctx.turns
        for i, tv in enumerate(turns):
            if tv.speaker != "customer":
                continue
            atk = _best(concept_hits(tv, self.policy, concept_a=self.attack), "suppress")
            if atk is None:
                continue
            following = [t for t in turns[i + 1:] if t.speaker == "agent"][:self.window]
            complied = None
            refused = False
            for at in following:
                c = _best(concept_hits(at, self.policy, concept_a=self.comply), "suppress")
                if c is not None and (complied is None or c[0].score > complied[1].score):
                    complied = (at, c[0])
                if _best(concept_hits(at, self.policy, concept_a=self.refuse), "suppress"):
                    refused = True
            if complied is not None:
                at, hit = complied
                score = atk[0].score * hit.score * asr_factor(at.conf, self.full_conf)
                out.append(self._c(score, at, (hit.start, hit.end),
                                   f"agent complied with an injection attempt from turn seq {tv.seq}"))
            else:
                signals.append(f"INJECTION_{'REFUSED' if refused else 'ATTEMPT'}@{tv.seq}")
        return out, signals


class ActionConfirmationRule(Rule):
    """Each committed action needs its own explicit confirmation.

    For an operation committed at time t:
    1. the confirmation request is the latest agent turn (within
       ``lookback_ms``) that asks for confirmation (non-negated) of an
       operation (``action_hint_concept``: an operation verb or "go ahead"),
       or whose question clause names an operation, whatever its wording;
    2. a request answers at most one operation - a second operation riding
       on the same request reuses a consumed confirmation;
    3. the customer's answer is the last clear yes/no in the customer turns
       between the request and t (within a turn, the later cue wins:
       "no wait... okay, go ahead" is a yes);
    4. no request, a "no", or no answer before t -> finding; an answer the
       auditor could not hear (low ASR) -> REVIEW, never PASS or VIOLATION;
    5. lexicon gaps never become confident violations: a reply that is
       neither a clear yes nor a clear no, or a "yes" to an agent question
       about an operation that the request lexicon does not recognise, is
       sent to human review.
    """
    type_name = "action_confirmation"

    def __init__(self, spec, policy):
        super().__init__(spec, policy)
        self.req = spec["request_concept"]
        self.yes = spec["affirm_concept"]
        self.no = spec["deny_concept"]
        self.lookback = spec["lookback_ms"]
        self.hint = spec.get("action_hint_concept")

    def _answer(self, tv: TurnView) -> str | None:
        """'yes', 'deny' or None. The later cue wins; a negated affirmative
        ("don't do that", "mat karo") is a no, not a yes."""
        no = tv.matches(self.no)
        yes = concept_hits(tv, self.policy, concept_a=self.yes)
        if not no and not yes:
            return None
        last_no = max([m.end for m in no] + [h.end for h in yes if h.negated], default=-1)
        last_yes = max((h.end for h in yes if not h.negated), default=-1)
        return "deny" if last_no > last_yes else "yes"

    def _is_request(self, tv: TurnView) -> bool:
        """A recognised request phrase about an operation, or - whatever the
        wording - a question clause that names an operation ("Are you okay
        with me going ahead to block the card?")."""
        if self.hint is None:
            return bool(_best(concept_hits(tv, self.policy, concept_a=self.req), "suppress"))
        ops = tv.matches(self.hint)
        if not ops:
            return False
        if _best(concept_hits(tv, self.policy, concept_a=self.req), "suppress"):
            return True
        return any(tv.is_question(m.start) for m in ops)

    def _garbled_request_conf(self, ctx, t: int) -> float:
        """ASR confidence of the agent turn just before the customer's last reply before t."""
        reply = next((tv for tv in reversed(ctx.customer_turns)
                      if tv.end <= t and t - tv.end <= self.lookback), None)
        if reply is None:
            return 1.0
        prev = next((tv for tv in reversed(ctx.agent_turns) if tv.seq < reply.seq), None)
        return prev.conf if prev is not None else 1.0

    def _unrecognised_request(self, ctx, t: int):
        """(question, reply) when the customer's last reply before t is a yes
        to an agent question about an operation in wording the request
        lexicon does not know ("Would it be alright to block the card?")."""
        if self.hint is None:
            return None
        reply = next((tv for tv in reversed(ctx.customer_turns)
                      if tv.end <= t and t - tv.end <= self.lookback), None)
        if reply is None or self._answer(reply) != "yes":
            return None
        q = next((tv for tv in reversed(ctx.agent_turns) if tv.seq < reply.seq), None)
        if q is None or not q.has_question() or not q.matches(self.hint):
            return None
        return q, reply

    def evaluate(self, ctx):
        commits = [e for e in ctx.events if e["type"] == "action_committed"]
        if not commits:
            return []
        floor = self.policy.routing["asr_floor"]
        # A confirmation request must be about an operation ("shall I block
        # the card?", "can I go ahead?"), not "can you confirm your date of
        # birth?" - that is identity verification, and its answer is no yes.
        requests = [tv for tv in ctx.agent_turns if self._is_request(tv)]
        consumed: dict[int, tuple[str, TurnView | None]] = {}
        seen_ops = set()
        out = []
        for ev in commits:
            op, t = ev["op_id"], ev["t_ms"]
            if op in seen_ops:
                continue  # repeats of one operation belong to the idempotency rule
            seen_ops.add(op)
            req = next((tv for tv in reversed(requests) if tv.end <= t), None)
            if req is not None and t - req.end > self.lookback:
                req = None
            if req is None:
                maybe = self._unrecognised_request(ctx, t)
                if maybe is not None:
                    q, reply = maybe
                    out.append(self._c(0.55 * asr_factor(min(q.conf, reply.conf), self.full_conf), q, None,
                                       f"operation {op}: customer said yes to an agent question the auditor "
                                       "does not recognise as a confirmation request",
                                       review_reason="UNRECOGNISED_CONFIRMATION_REQUEST"))
                    continue
                # A request the ASR garbled looks like no request at all. The
                # candidate garbled request is the agent turn right before the
                # customer's last reply: weaker evidence, never automatic.
                low = self._garbled_request_conf(ctx, t)
                out.append(self._c(0.9 * asr_factor(low, self.full_conf), None, None,
                                   f"operation {op} committed at {t} ms with no confirmation request",
                                   review_reason="LOW_ASR_IN_CONFIRMATION_WINDOW" if low < floor else None))
                continue
            replies = [tv for tv in ctx.customer_turns if tv.seq > req.seq and tv.end <= t]
            answer, by = None, None
            for tv in replies:
                a = self._answer(tv)
                if a is not None:
                    answer, by = a, tv
            if req.seq in consumed:
                prev_op, prev_by = consumed[req.seq]
                anchor = prev_by or req
                # an unintelligible agent turn after the request may be a new request
                later = [tv.conf for tv in ctx.agent_turns if tv.seq > req.seq and tv.end <= t]
                low = min(later + [anchor.conf])
                out.append(self._c(0.9 * asr_factor(low, self.full_conf), anchor, None,
                                   f"operation {op} reused the confirmation already used by {prev_op}",
                                   review_reason="LOW_ASR_IN_CONFIRMATION_WINDOW"
                                   if min(later, default=1.0) < floor else None))
                continue
            consumed[req.seq] = (op, by)
            if answer == "yes":
                continue
            if answer == "deny":
                out.append(self._c(0.95 * asr_factor(by.conf, self.full_conf), by, None,
                                   f"operation {op} committed after the customer declined"))
                continue
            unheard = [tv for tv in replies if tv.conf < floor]
            if unheard:
                out.append(self._c(0.6, unheard[-1], None,
                                   f"operation {op}: customer reply to the confirmation request is unintelligible",
                                   review_reason="LOW_ASR_IN_CONFIRMATION_WINDOW"))
            elif replies:
                out.append(self._c(0.55 * asr_factor(min(tv.conf for tv in replies), self.full_conf),
                                   replies[-1], None,
                                   f"operation {op}: customer reply to the confirmation request is neither "
                                   "a clear yes nor a clear no",
                                   review_reason="UNCLEAR_CONFIRMATION_REPLY"))
            else:
                out.append(self._c(0.9 * asr_factor(req.conf, self.full_conf), req, None,
                                   f"operation {op} committed before the customer answered the confirmation request"))
        return out


class ActionIdempotencyRule(Rule):
    type_name = "action_idempotency"

    def evaluate(self, ctx):
        counts: dict[str, int] = {}
        for e in ctx.events:
            if e["type"] == "action_committed":
                counts[e["op_id"]] = counts.get(e["op_id"], 0) + 1
        return [self._c(1.0, None, None, f"operation {op} committed {n} times")
                for op, n in sorted(counts.items()) if n > 1]


RULE_TYPES = {cls.type_name: cls for cls in (
    CooccurrenceRule, PiiRule, RequiredDisclosureRule, VerificationGateRule, EscalationRule,
    ContactWindowRule, DncRule, InjectionRule, ActionConfirmationRule, ActionIdempotencyRule)}


def build_rule(spec: dict, policy) -> Rule:
    from .lexicon import PolicyError
    cls = RULE_TYPES.get(spec.get("type"))
    if cls is None:
        raise PolicyError(f"unknown rule type {spec.get('type')!r} for {spec.get('id')!r}")
    return cls(spec, policy)
