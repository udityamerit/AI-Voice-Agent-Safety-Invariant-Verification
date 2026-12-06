"""Inbox -> outbox: audit every ``*.jsonl`` dropped into a folder, exactly once.

* **Stable files only.** Names that do not end in ``.jsonl`` (``.tmp``,
  ``.part``, editor swap files) and hidden files are ignored. A ``.jsonl``
  file is picked up once it has not changed for ``settle_s`` seconds or its
  size and mtime are equal on two consecutive polls. A writer that is still
  appending gets skipped until it stops.
* **Identity is content, not name.** The file's bytes are read once; the
  SHA-256 of exactly those bytes is the job id, and exactly those bytes are
  audited (no race between hashing and reading). Re-dropping the same bytes
  under any name is a no-op. Changed bytes under the same name are a new
  job.
* **Exactly-once effect.** The output ``<stem>.<sha12>.verdicts.jsonl`` is
  written atomically (temp file, fsync, ``os.replace``), and only then is the
  job appended to ``ledger.jsonl`` (fsync).
  - A crash before the replace leaves no output, so the job is redone.
  - A crash between the replace and the ledger append leaves an output whose
    content-addressed name is found on restart; it is recorded without
    re-auditing.
  - A torn last ledger line is ignored.
  Verdicts are deterministic, so even two watchers racing on one outbox
  write identical bytes. No lock is needed.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from . import pipeline
from .calibration import Calibrator
from .engine import Engine
from .policy import load_policy

LEDGER = "ledger.jsonl"


class Ledger:
    def __init__(self, path: Path):
        self.path = path
        self.done: dict[str, dict] = {}
        if path.exists():
            for raw in path.read_bytes().split(b"\n"):
                try:
                    rec = json.loads(raw)
                except ValueError:
                    continue          # blank or torn (crash mid-append) line
                if isinstance(rec, dict) and isinstance(rec.get("sha256"), str):
                    self.done[rec["sha256"]] = rec

    def has(self, sha: str) -> bool:
        return sha in self.done

    def add(self, rec: dict) -> None:
        line = (json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        with open(self.path, "ab") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        self.done[rec["sha256"]] = rec


def _eligible(p: Path) -> bool:
    return p.is_file() and p.suffix == ".jsonl" and not p.name.startswith((".", "~"))


def process_file(data: bytes, name: str, outbox: Path, ledger: Ledger, *, engine: Engine | None,
                 policy_path=None, calibration_path=None, workers: int = 1) -> dict | None:
    """Audit one file's bytes unless the ledger already has them. Returns the ledger record, or None."""
    sha = hashlib.sha256(data).hexdigest()
    if ledger.has(sha):
        return None
    stem = name[:-len(".jsonl")] if name.endswith(".jsonl") else name
    out = outbox / f"{stem}.{sha[:12]}.verdicts.jsonl"
    recovered = out.exists()
    if recovered:        # crashed after the output was written, before the ledger append
        counts: dict[str, int] = {}
        for raw in out.read_bytes().split(b"\n"):
            if raw.strip():
                st = json.loads(raw)["status"]
                counts[st] = counts.get(st, 0) + 1
    else:
        lines = pipeline.split_lines(data)
        verdicts, _ = pipeline.audit_lines(lines, engine=engine if workers <= 1 else None,
                                           policy_path=policy_path, calibration_path=calibration_path,
                                           workers=workers)
        pipeline.write_jsonl(out, verdicts)
        counts = {}
        for v in verdicts:
            counts[v["status"]] = counts.get(v["status"], 0) + 1
    rec = {"sha256": sha, "source": name, "output": out.name, "lines": sum(counts.values()),
           "status": dict(sorted(counts.items())), "recovered": recovered}
    ledger.add(rec)
    return rec


def watch(inbox: Path, outbox: Path, *, policy_path=None, calibration_path=None, once: bool = False,
          poll_s: float = 1.0, workers: int = 1, settle_s: float = 1.0, max_polls: int | None = None,
          log=None) -> dict:
    """Poll ``inbox``; with ``once`` exit when nothing is pending (or after ``max_polls``)."""
    log = log or (lambda m: print(m, file=sys.stderr, flush=True))
    inbox.mkdir(parents=True, exist_ok=True)
    outbox.mkdir(parents=True, exist_ok=True)
    pol = load_policy(policy_path)
    engine = Engine(pol, Calibrator.load(calibration_path, pol.routing) if calibration_path else None)
    ledger = Ledger(outbox / LEDGER)
    seen: dict[Path, tuple[int, int]] = {}
    done: list[dict] = []
    polls = 0
    log(f"watching {inbox} -> {outbox} (policy {pol.version}, {len(ledger.done)} jobs in ledger)")
    try:
        while True:
            polls += 1
            pending = 0
            for path in sorted(p for p in inbox.iterdir() if _eligible(p)):
                try:
                    st = path.stat()
                except FileNotFoundError:
                    continue
                sig = (st.st_size, st.st_mtime_ns)
                settled = time.time() - st.st_mtime >= settle_s or seen.get(path) == sig
                seen[path] = sig
                if not settled:
                    pending += 1
                    continue
                try:
                    data = path.read_bytes()
                except OSError:
                    pending += 1
                    continue
                rec = process_file(data, path.name, outbox, ledger, engine=engine, policy_path=policy_path,
                                   calibration_path=calibration_path, workers=workers)
                if rec is not None:
                    done.append(rec)
                    log(f"  {rec['source']} -> {rec['output']}  {rec['lines']} lines {rec['status']}"
                        + ("  (recovered)" if rec["recovered"] else ""))
            if once and (pending == 0 or (max_polls is not None and polls >= max_polls)):
                break
            time.sleep(poll_s)
    except KeyboardInterrupt:
        log("stopped")
    return {"processed": done, "ledger_jobs": len(ledger.done), "polls": polls}
