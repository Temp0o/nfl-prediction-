"""Experiment log: one small JSON record per run (committed to git), predictions kept outside git.

A record names everything needed to reproduce and compare a run: code commit (+ dirty flag), model spec hash,
config hash, data snapshot id and hashes, seasons scored, environment, and metrics with confidence intervals.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .provenance import canonical_json, utc_now_iso


def new_run_id(name: str, spec_hash: str, window: str, now: str | None = None) -> str:
    stamp = re.sub(r"[-:]", "", (now or utc_now_iso()))
    safe = re.sub(r"[^A-Za-z0-9+_.-]", "-", f"{name}@{window}")
    return f"{stamp}_{safe}_{spec_hash[:8]}"


def write_record(record: dict, records_dir: Path) -> Path:
    records_dir = Path(records_dir)
    records_dir.mkdir(parents=True, exist_ok=True)
    path = records_dir / f"{record['run_id']}.json"
    if path.exists():
        raise FileExistsError(f"run record already exists: {path} (records are append-only)")
    path.write_text(json.dumps(json.loads(canonical_json(record)), indent=2, sort_keys=True) + "\n")
    return path


def load_record(run_id: str, records_dir: Path) -> dict:
    path = Path(records_dir) / f"{run_id}.json"
    if not path.exists():
        matches = sorted(Path(records_dir).glob(f"*{run_id}*.json"))
        if len(matches) != 1:
            raise FileNotFoundError(f"run {run_id!r}: {len(matches)} matching records in {records_dir}")
        path = matches[0]
    return json.loads(path.read_text())


def load_records(records_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(records_dir).glob("*.json"))]


def log_lockbox_access(cfg_log: Path, entry: dict) -> None:
    cfg_log = Path(cfg_log)
    cfg_log.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg_log, "a") as f:
        f.write(canonical_json(entry) + "\n")
