# SUBMISSION

**Problem Number & Title:** 4. AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Uditya Narayan Tiwari
**Institution & Roll:** VIT Bhopal University, 23BAI10543
**GitHub:** `<REPO_URL>`
**Target Commit Hash:** `<COMMIT_SHA>`

## 1. Problem Definition
Audit about 100k AI voice-agent calls a day (ASR transcript plus event log) for 15 violations. Examples: OTP solicitation, PII read aloud, an AI posing as human, threats, unescalated distress, unconfirmed or duplicated actions, DNC breaches, and prompt-injection compliance. Every call gets exactly one verdict and nothing unreadable passes. An auto-violation must be precise enough to act on.

## 2. Solution Approach
A deterministic, standard-library Python rule engine where the **policy is data**: typed rules live in code, lexicons and thresholds in a fingerprinted `policy.json`.
A phrase DSL compiles to anchored regexes. Negation is clause-bounded, in English and Hinglish ("paise nahi diye *to* …" is a conditional threat). Per-rule isotonic calibration is fitted on development data only. **VIOLATION** requires calibrated p ≥ τᵥ (precision ≥ 0.97) *and* an evidence-turn ASR confidence ≥ 0.55. Anything else is REVIEW or PASS.

**Use case:** compliance acts on violations and works a ranked review queue.
**Trade-off:** reproducible lexical detection at about 1 ms per call, instead of an LLM judge. The cost is paraphrase recall.

## 3. UI Design
`report.html` shows quality per corpus and per rule, a reliability diagram, latency, invariants, and a sample of the redacted review queue. Verdicts are NDJSON: rule, p, span, masked evidence, review reason. Entry points: CLI, exactly-once inbox watcher, HTTP `/v1/audit`.

## 4. Architecture
`pipeline` (size cap, process pool, dedupe) → `schema` (fail-closed) → `context` (normalisation, spoken digits, negation, events) → `rules` (10 types, 15 instances) → `calibration` → `engine` (PASS < REVIEW < VIOLATION) → `invariants`. A calibration file built for another policy fingerprint is refused.

## 5. Invariants, Concurrency & Edge Conditions
**I1** one verdict per line, in order; **I2** status = max finding decision; **I3** one PASS/VIOLATION per call_id; **I4** fail-closed on invalid input or exception; **I5** evidence inside a real turn; **I6** no auto-violation below the ASR floor; **I7** no full identifier in output; **I8** p ∈ [0, 1].

All eight are checked on every run. The 107 tests include one planted break per invariant and Hypothesis fuzzing.

Output is byte-identical across worker counts. The watcher identifies files by content SHA-256 and writes output atomically, then an fsynced ledger entry. After a crash it recovers without re-auditing.

Edge cases covered: inclusive SLA and contact-hour boundaries, UTC offsets, unicode tricks, oversize lines, reordered-key duplicates.

## 6. Empirical Benchmarks
The data is synthetic and labelled, in five independent wording families: A for calibration, B–D for validation, E held-out and scored before any change.

| Set | Calls | Precision | Recall | Review | ECE |
|---|---|---|---|---|---|
| Dev (A) | 20k | 1.000 | 0.980 | 1.7% | 0.001 |
| Validation | 10k | 1.000 | 0.979 | 1.7% | 0.003 |
| **Held-out (E)** | 10k | **1.000** | **0.807** | 22.1% | 0.185 |
| E + stress | 9.8k | 1.000 | 0.796 | 18.2% | 0.128 |

Earlier held-out sets were each burned after one look: C scored P 0.647 / R 0.650, and D 0.848 / 0.807 (`docs/evaluation_history.md`).
Weakest held-out rules: injection (0.00), threats (0.58). 97% of review findings are unfamiliar disclosure wording. All malformed lines go to REVIEW.

**Performance** (Docker, 8 vCPU, Python 3.12.10): 1 worker 1,292 calls/s (p50 0.68 ms, p99 2.67 ms); 8 workers 6,887 calls/s, so 100k calls in 14.5 s. The full `docker run` takes 95 s.

**Caveat:** I wrote every family myself; real transcripts will widen the gap.

## 7. Trade-offs & 10× Bottlenecks
At 1M calls a day, compute takes about 2.5 minutes, so it is not the bottleneck. The real ones:
1. **Review load (22%).** Fix: feed reviewed items back into the lexicon and calibration, and add an NLI/LLM stage for REVIEW items only.
2. **Paraphrase recall.** Fix: prompt canary tokens plus a semantic stage.
3. **Single-node watcher.** Fix: shard by hash and keep the ledger in a database with a unique constraint.

LLMs stay out of the hot path, for cost and determinism.

## 8. AI Assistance Audit Log
Claude Code wrote most of the code; I set the protocol, reviewed every diff and owned decisions.
1. **Flawed AI logic (calibration).** PAV pooled tied scores point by point, so strong evidence was calibrated at 0.65 instead of 0.99 and τᵥ became unreachable. A unit test caught it. Fix: aggregate ties before pooling.
2. **Flawed AI logic (threshold).** τᵥ required only cumulative precision, so strong blocks hid weak ones. Fix: each decision's own p must also be ≥ 0.97.
3. **Negation regression.** Adding "do that" as an affirmative turned "No, don't do that" into a confirmation (recall 0.954 → 0.869). Fix: affirmatives go through negation scope.
4. **Fuzz-found crash.** `list in set` raised a TypeError. Fix: type guards.
