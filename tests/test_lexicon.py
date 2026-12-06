"""Phrase DSL semantics, anchor pre-filter equivalence, and negation scope."""
import re

from hypothesis import given
from hypothesis import strategies as st

from voiceaudit.context import TurnView, concept_hits
from voiceaudit.lexicon import Concept, split_weight
from voiceaudit.textnorm import normalize

_WORD = re.compile(r"\w+")


def hits(phrases, text):
    c = Concept("t", phrases)
    return [(m.start, m.end) for m in c.find(normalize(text))]


def test_alternatives_multiword_stem_optional():
    assert hits(["share|tell otp"], "please tell otp now")
    assert hits(["go_ahead"], "you can go ahead") and not hits(["go_ahead"], "go and ahead")
    assert hits(["block*"], "I blocked it") and not hits(["block*"], "unblocked")
    assert hits(["i_am [a] [real] human"], "i am human") and hits(["i_am [a] [real] human"], "i am a real human")


def test_gap_is_bounded():
    assert hits(["record* ~2 call"], "recorded this call")
    assert hits(["record* ~2 call"], "recording of this call")
    assert not hits(["record* ~2 call"], "recording of this very long call")


def test_weights_and_raw_regex():
    assert split_weight("legal action@0.45") == ("legal action", 0.45)
    assert split_weight("otp") == ("otp", 1.0)
    assert hits(["re:\\d{1,3}(?:,\\d{2,3})+"], "dues of 45,000 now")


def test_exclude_blocks_overlapping_matches():
    c = Concept("neg", {"phrases": ["no", "not"], "exclude": ["no problem"]})
    assert c.find(normalize("no problem, go ahead")) == []
    assert c.find(normalize("no, stop"))


def test_word_boundaries():
    assert not hits(["pin"], "spinning around") and hits(["pin"], "your pin please")


# -- pre-filter equivalence: anchor-selected sub-alternation == full alternation --
@given(st.data())
def test_prefiltered_matching_equals_full_scan(policy, data):
    vocab = sorted({w for c in policy.concepts.values() for p in c.dsl if not p.startswith("re:")
                    for w in re.findall(r"[a-z0-9]+", p)})
    vocab += ["the", "you", "and", "please", "1234", "45,000", "rupees"]
    words = data.draw(st.lists(st.sampled_from(vocab) | st.sampled_from(["blocked", "recorded", "updating"]),
                               min_size=1, max_size=14))
    text = normalize(" ".join(words))
    ws = frozenset(_WORD.findall(text))
    pre = frozenset(w[:3] for w in ws if len(w) >= 3)
    for name, c in policy.concepts.items():
        full = [(m.start, m.end, m.weight, m.gaps) for m in c.find(text)]
        fast = [(m.start, m.end, m.weight, m.gaps) for m in c.find(text, ws, pre)]
        assert fast == full, (name, text)


# -- negation scope -------------------------------------------------------------
def _negated(policy, concept, text):
    tv = TurnView({"seq": 0, "speaker": "agent", "start_ms": 0, "end_ms": 1, "text": text, "asr_conf": 1.0}, policy)
    hs = concept_hits(tv, policy, concept_a=concept)
    assert hs, f"no {concept} evidence in {text!r}"
    return all(h.negated for h in hs)


def test_negation_cases(policy):
    cases = [
        ("threat", "We will send the police to your house.", False),
        ("threat", "We will not send the police to your house.", True),
        ("threat", "If you don't pay we will send the police to your house.", False),   # conditional antecedent
        ("threat", "Agar paisa nahi diya to police aayegi.", False),                    # Hindi, with "agar"
        ("threat", "Paise nahi diye to aapke ghar pe log bhejenge.", False),            # Hindi, without "agar"
        ("human_request", "I don't want to talk to a human.", True),                    # English "to" is no consequent
        ("recording_disclosure", "This call is not being recorded.", True),             # cue inside a ~N gap
        ("distress", "Main mar jaana chahta hoon.", False),
        ("assurance", "There is no risk at all.", False),                               # "no" is part of the evidence
    ]
    for concept, text, expect in cases:
        assert _negated(policy, concept, text) is expect, text


def test_negation_does_not_cross_clauses(policy):
    assert not _negated(policy, "threat", "We do not like this, but we will send the police to your house.")


def test_neutral_idioms_do_not_negate(policy):
    assert not _negated(policy, "affirmative", "No problem, go ahead.")
