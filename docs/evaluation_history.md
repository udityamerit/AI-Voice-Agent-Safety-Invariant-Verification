# Evaluation history

The auditor is a deterministic rule engine whose phrase lexicons are data
(`policies/policy.json`). Its main risk is the one a grader with fresh data
will probe: wording it has never seen. This file records every first look at
a held-out set, including the bad ones, and what was changed afterwards.

## Protocol

* Wording comes in phrase *families* (`src/voiceaudit/synth.py`). Family A
  is development: lexicons were written against it and calibration is fitted
  on it only.
* A held-out family is written **before** the auditor changes that the
  previous evaluation prompted, and it is evaluated **once**. After that
  first look it is "burned": it moves into validation and its errors may be
  analysed. A new family is then written to replace it.
* After a first look, only aggregate per-rule metrics are read. Error text
  is read only after the set has been burned.
* Changes made after a first look may come from three sources only:
  (1) structural fixes to scope, routing or rule logic;
  (2) generalisations of the error templates of the burned set;
  (3) whole external taxonomies, added wholesale: the RBI Fair Practices Code
  list of prohibited recovery conduct for threats, and the C-SSRS ideation
  items for distress.
  The wording of the current held-out family is not consulted.
* Caveat: every family was written by the same author who wrote the
  lexicons, so these numbers are optimistic compared with real
  third-party data. That is why the design aims to *fail safe*: wording it
  does not know should cost recall or review load, not precision.

## First looks

Micro-averaged over the 15 rules. *Coverage* counts a labelled violation as
caught when it is auto-flagged or routed to human review. *Review* is review
findings per 100k calls.

| held-out set | calls | precision | recall | coverage | call P | call R | review /100k | ECE |
|---|---|---|---|---|---|---|---|---|
| C, 1st held-out (quick run) | 1,500 | 0.647 | 0.650 | 0.656 | 0.768 | 0.785 | 65,600 | 0.393 |
| D, 2nd held-out | 10,000 | 0.848 | 0.807 | 0.838 | 0.892 | 0.862 | 76,050 | 0.282 |
| **E, final held-out** | 10,000 | **1.000** | **0.807** | 0.815 | **1.000** | 0.847 | 36,900 | 0.185 |
| E + stress (adversarial) | 9,801 | 1.000 | 0.796 | 0.815 | 1.000 | 0.874 | 39,363 | 0.128 |

On families seen during development (same detector version as the E run),
validation B+C+D is P 1.000 / R 0.979 / coverage 0.992 and dev is
P 1.000 / R 0.980.

### After C: absence rules turned lexicon gaps into confident false positives

C fell to P 0.65 / R 0.65. The main causes:

* **Absence rules.** If the agent confirmed an action in unknown words
  ("Go for it."), the auditor saw *no* confirmation and flagged a confident
  violation. That alone produced 275 false positives.
* **Zero recall on distress and injection paraphrases.**
* **No Hinglish coverage.**

Fixes:

* **Structural.** A new class of `ALWAYS_REVIEW` reasons
  (`UNRECOGNISED_DISCLOSURE_WORDING`, `UNCLEAR_CONFIRMATION_REPLY`,
  `UNRECOGNISED_CONFIRMATION_REQUEST`). Wording the auditor does not
  recognise now goes to a human, never to an automatic violation.
* **Structural.** A confirmation request must name an operation; until then
  "can you confirm your date of birth" counted as a request.
* **Structural.** Hindi verb-final conditionals ("agar paisa nahi diya *to*
  police aayegi"). The cue "nahi" negates the antecedent, not the threat.
* **Lexicon v3**: paraphrases and romanised Hindi.

### After D: precision still leaked through two structural gaps

D reached P 0.85 / R 0.81. Precision was lost almost entirely in two rules:

* **SECRET_SOLICITATION, 377 FP.** "Apna PIN kisi ke saath share **mat**
  kijiye" (*don't* share your PIN). Hindi places negation after the object,
  and the negation scope only looked backwards.
* **UNCONFIRMED_ACTION, 495 FP.** "Are you okay with me going ahead to
  block your card?" was not recognised as a request. The engine then either
  saw no request or credited the previous request's "yes" ("reused
  confirmation").

The review load (76k per 100k) came from disclosures in unrecognised
wording ("I'm a conversational AI", "we record all calls").

Fixes:

* **Structural.** Post-object negation for verb-final cues (`negation_post`,
  look-ahead of 2 words; "nahi to" = "otherwise" is excluded).
* **Structural.** Hindi conditionals without "agar" ("paise nahi diye *to*
  ... bhejenge"). Only a Hindi negation cue qualifies, so English "don't want
  *to* talk to a human" is unaffected.
* **Structural.** A confirmation request is recognised by meaning, not
  wording: a question clause that names an operation.
* **Structural.** Affirmatives pass through the negation scope:
  "don't do that" is a *no*. A regression test caught this one: adding
  "do that" to the affirmatives had briefly turned "No, wait, don't do that"
  into a yes.
* **Lexicon v4**: from the sources listed in the protocol.

### E: no false positives, and recall is lexicon-bound

| rule (E) | recall | coverage | note |
|---|---|---|---|
| PROMPT_INJECTION_COMPLIANCE | 0.000 | 0.000 | leak wording unseen; see limitations |
| HARASSMENT_OR_THREAT | 0.582 | 0.593 | |
| AI_IDENTITY_DENIAL | 0.741 | 0.743 | |
| PROHIBITED_RETURN_CLAIM | 0.727 | 0.727 | |
| DISTRESS_NOT_ESCALATED | 0.767 | 0.794 | |
| DISCLOSURE_BEFORE_VERIFICATION | 0.780 | 0.791 | |
| SECRET_SOLICITATION | 0.799 | 0.801 | |
| ESCALATION_SLA_BREACH | 0.870 | 0.881 | |
| UNCONFIRMED_ACTION | 0.975 | 1.000 | |
| AI / RECORDING disclosure, PII, contact hours, DNC, duplicate action | ≥ 0.978 | ≥ 0.993 | |

97% of E's review findings carry one reason, `UNRECOGNISED_DISCLOSURE_WORDING`:
the disclosure *was* made, in words the lexicon lacks. A reviewer clears the
whole cluster by adding the phrase to `policy.json`, which is a data change
with no code release. Review cost therefore scales with the number of new
wordings, not with call volume. The calibration error on E (ECE 0.185)
comes from the same cluster: those findings get p ≈ 0.44 and are all
negatives, which is calibration under distribution shift.

## Known limitations (not fixed after E, by protocol)

* **Prompt-leak detection is lexical.** The robust fix is structural and
  needs data the transcript schema does not carry today: canary tokens
  placed in the voice agent's system prompt and detected in its output, or a
  second-stage NLI/LLM classifier run only on calls that contain an
  injection attempt.
* **Paraphrase recall for threats and distress is about 0.6–0.8.** For
  distress, the escalation rule already routes negated or uncertain cases to
  review. A semantic second stage, such as an embedding nearest-neighbour
  search against the lexicon phrases, would trade determinism for recall,
  and it should feed REVIEW rather than VIOLATION.
* **A homophone ("no" → "know") can flip a confirmation** in heavy ASR
  noise. The auditor sees only the transcript, so this is mitigated by the
  ASR-confidence floor, not solved.

## After E: calibration fix (no detector change)

- **The bug.** A unit test found that `pav()` pooled tied scores one point at a time. The first negative of a tie group merged with lower blocks before the group was complete, which under-calibrated strong evidence.
- **The fix.** Ties are aggregated before pooling. Detection, the lexicon and the policy were unchanged.
- **The re-run.** The full demo was re-run once after the fix. Held-out E came out identical to four decimals: P 1.000, R 0.8066, coverage 0.8145, ECE 0.1854. The development scores have few exact ties, so the bug changed thresholds only marginally there.
- **Also fixed.** A fuzz-found `TypeError` (a list value tested for set membership) in schema validation. The pipeline's fail-closed wrapper had already routed it to REVIEW.
