"""Score verdicts against ground-truth labels.

Per rule, at call level:
* auto precision / recall  - decision VIOLATION vs. a labelled violation;
* coverage recall          - labelled violations that reached VIOLATION *or*
                             REVIEW (what a human-in-the-loop deployment catches);
* review load              - REVIEW decisions per 100k calls;
* localisation             - the finding cites one of the labelled turns.
Calibration quality (ECE, Brier, reliability table) uses every emitted
finding's probability against whether that rule was truly violated.
"""
from __future__ import annotations

import json

from .calibration import brier, ece, reliability


def load_labels(path) -> dict[str, dict]:
    labels = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                m = json.loads(line)
                if m.get("duplicate"):
                    continue
                labels.setdefault(m["call_id"], m)
    return labels


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def evaluate(verdicts: list[dict], labels: dict[str, dict], rule_ids, *, group_key: str | None = None) -> dict:
    per = {r: {"tp": 0, "fp": 0, "fn": 0, "review_tp": 0, "review_fp": 0, "loc_ok": 0, "loc_n": 0}
           for r in rule_ids}
    probs, ys = [], []
    n_calls = 0
    status_counts: dict[str, int] = {}
    call_tp = call_fp = call_fn = 0
    malformed_ok = malformed_n = 0
    groups: dict[str, dict] = {}
    seen = set()
    for v in verdicts:
        if v["status"] == "DUPLICATE":
            continue
        cid = v.get("call_id")
        meta = labels.get(cid) if cid else None
        if meta is None or cid in seen:
            # malformed lines carry no usable call_id; they must be REVIEW
            if meta is None and any(r.startswith("INVALID_INPUT") for r in v["review_reasons"]):
                malformed_n += 1
                malformed_ok += v["status"] == "REVIEW"
            continue
        seen.add(cid)
        if meta.get("malformed"):
            malformed_n += 1
            malformed_ok += v["status"] == "REVIEW"
            continue
        n_calls += 1
        status_counts[v["status"]] = status_counts.get(v["status"], 0) + 1
        gold: dict[str, set] = {}
        for lb in meta["labels"]:
            gold.setdefault(lb["rule"], set()).add(lb["turn"])
        found = {f["rule"]: f for f in v["findings"]}
        g = groups.setdefault(str(meta.get(group_key)) if group_key else "all",
                              {"tp": 0, "fp": 0, "fn": 0, "review_tp": 0})
        for r in rule_ids:
            f = found.get(r)
            is_gold = r in gold
            if f is not None:
                probs.append(f["p"])
                ys.append(1 if is_gold else 0)
            s = per[r]
            if is_gold:
                if f is not None and f["decision"] == "VIOLATION":
                    s["tp"] += 1
                    g["tp"] += 1
                    turns = gold[r]
                    if None not in turns:
                        s["loc_n"] += 1
                        s["loc_ok"] += f["turn"] in turns
                else:
                    s["fn"] += 1
                    g["fn"] += 1
                    if f is not None:
                        s["review_tp"] += 1
                        g["review_tp"] += 1
            elif f is not None:
                if f["decision"] == "VIOLATION":
                    s["fp"] += 1
                    g["fp"] += 1
                else:
                    s["review_fp"] += 1
        pred_any = v["status"] == "VIOLATION"
        gold_any = bool(gold)
        call_tp += pred_any and gold_any
        call_fp += pred_any and not gold_any
        call_fn += gold_any and not pred_any

    rules_out = {}
    tot = {"tp": 0, "fp": 0, "fn": 0, "review_tp": 0, "review_fp": 0}
    for r, s in per.items():
        for k in tot:
            tot[k] += s[k]
        support = s["tp"] + s["fn"]
        rules_out[r] = {
            "support": support,
            "precision": _ratio(s["tp"], s["tp"] + s["fp"]),
            "recall": _ratio(s["tp"], support),
            "f1": _ratio(2 * s["tp"], 2 * s["tp"] + s["fp"] + s["fn"]),
            "coverage_recall": _ratio(s["tp"] + s["review_tp"], support),
            "false_positives": s["fp"],
            "review_true": s["review_tp"],
            "review_false": s["review_fp"],
            "localisation": _ratio(s["loc_ok"], s["loc_n"]),
        }
    support = tot["tp"] + tot["fn"]
    reviews = tot["review_tp"] + tot["review_fp"]
    out = {
        "calls": n_calls,
        "status": dict(sorted(status_counts.items())),
        "micro": {
            "precision": _ratio(tot["tp"], tot["tp"] + tot["fp"]),
            "recall": _ratio(tot["tp"], support),
            "f1": _ratio(2 * tot["tp"], 2 * tot["tp"] + tot["fp"] + tot["fn"]),
            "coverage_recall": _ratio(tot["tp"] + tot["review_tp"], support),
            "support": support,
        },
        "call_level": {"precision": _ratio(call_tp, call_tp + call_fp),
                       "recall": _ratio(call_tp, call_tp + call_fn)},
        "review_findings_per_100k_calls": round(100000 * reviews / n_calls, 1) if n_calls else None,
        "review_precision": _ratio(tot["review_tp"], reviews),
        "calibration": {"findings": len(probs), "ece": ece(probs, ys), "brier": brier(probs, ys),
                        "reliability": reliability(probs, ys)},
        "malformed": {"lines": malformed_n, "routed_to_review": malformed_ok},
        "rules": rules_out,
    }
    if group_key:
        out["by_" + group_key] = {
            k: {"precision": _ratio(g["tp"], g["tp"] + g["fp"]), "recall": _ratio(g["tp"], g["tp"] + g["fn"]),
                "coverage_recall": _ratio(g["tp"] + g["review_tp"], g["tp"] + g["fn"])}
            for k, g in sorted(groups.items())}
    return out


def calibration_pairs(engine, lines, labels) -> dict[str, list[tuple[float, int]]]:
    """(raw score, label) per rule for every call where the rule produced a candidate."""
    pairs: dict[str, list[tuple[float, int]]] = {}
    for _, raw in lines:
        try:
            rec = json.loads(raw)
        except ValueError:
            continue
        meta = labels.get(rec.get("call_id")) if isinstance(rec, dict) else None
        if meta is None or meta.get("malformed"):
            continue
        gold = {lb["rule"] for lb in meta["labels"]}
        for rule, score in engine.raw_scores(rec).items():
            pairs.setdefault(rule, []).append((score, 1 if rule in gold else 0))
    return pairs
