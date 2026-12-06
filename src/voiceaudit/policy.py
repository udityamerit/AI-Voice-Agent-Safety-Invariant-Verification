"""Load and compile a policy file into immutable, thread-safe objects."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from .lexicon import Concept, PolicyError

DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "policies" / "policy.json"
SEVERITY_RANK = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


class CompiledPolicy:
    def __init__(self, data: dict):
        from .rules import build_rule  # local import: rules depend on this module

        self.data = data
        self.version = data["policy_version"]
        self.fingerprint = hashlib.sha256(
            json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
        self.limits = dict(data["limits"])
        self.routing = dict(data["routing"])
        self.scope = dict(data["scope"])
        self.concepts = {name: Concept(name, spec) for name, spec in data["concepts"].items()}
        self.clause_rx = re.compile(self.scope["clause_boundary"].removeprefix("re:"))
        self.negation_rx = re.compile(self.scope["negation_boundary"].removeprefix("re:"))
        self.question_rx = re.compile(self.scope["question_lead"].removeprefix("re:"))
        self.conditional_rx = re.compile(self.scope["conditional_lead"].removeprefix("re:"))
        self.subject_rx = re.compile(self.scope["subject_start"].removeprefix("re:"))
        self.cond_vf_rx = re.compile(self.scope.get("conditional_lead_verb_final", "re:(?!)").removeprefix("re:"))
        self.conseq_vf_rx = re.compile(self.scope.get("consequent_marker_verb_final", "re:(?!)").removeprefix("re:"))
        self.neg_vf_rx = re.compile(self.scope.get("negation_cue_verb_final", "re:(?!)").removeprefix("re:"))
        if "negation" not in self.concepts:
            raise PolicyError("policy must define the 'negation' concept")
        ids = [r["id"] for r in data["rules"]]
        if len(ids) != len(set(ids)):
            raise PolicyError("duplicate rule id")
        self.rules = tuple(build_rule(spec, self) for spec in data["rules"])
        for r in self.rules:
            if r.severity not in SEVERITY_RANK:
                raise PolicyError(f"{r.id}: unknown severity {r.severity}")
            for c in r.concepts_used():
                if c not in self.concepts:
                    raise PolicyError(f"{r.id}: unknown concept {c!r}")
        self.rule_ids = tuple(ids)


def policy_path(path: str | Path | None = None) -> Path:
    """Explicit path, else $VOICEAUDIT_POLICY, else the repository's policies/policy.json."""
    if path:
        return Path(path)
    env = os.environ.get("VOICEAUDIT_POLICY")
    return Path(env) if env else DEFAULT_POLICY


def load_policy(path: str | Path | None = None) -> CompiledPolicy:
    with open(policy_path(path), encoding="utf-8") as fh:
        return CompiledPolicy(json.load(fh))
