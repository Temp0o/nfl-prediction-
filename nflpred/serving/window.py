"""The window snapshot: a Phase 1 snapshot that is guaranteed to be a NEW snapshot, completed now.

The serving sequence for an official entry is  refresh sweep -> build -> validate -> WINDOW SNAPSHOT -> issue.  Phase 1 snapshots are content-addressed:
`SnapshotStore.create` returns the existing snapshot, with its old creation time, whenever the files are byte-identical. A sweep that finds nothing
changed (the usual case on a Sunday morning: the data only change when games are played) therefore yields the OLD snapshot, which was completed before the
final cutoff and can never support an official entry. That would make the official path unreachable exactly when everything is quiet.

The window snapshot adds ONE small file, `serving/window_stamp.json`, to the unchanged Phase 1 tables. The stamp names the moment it was made and the state
of the raw files and of the source-check log, so each window gets its own snapshot id and its own creation time, while every Phase 1 table blob is
byte-for-byte what `nflpred data snapshot` would have stored. The Phase 1 code and tables are not touched. The snapshot keeps `source.kind =
"phase1_processed"`, so it can serve as a schedule witness for later games like any other Phase 1 snapshot.

The stamp is not evidence about any record: it dates the snapshot, nothing else. How current the sources are is the horizon file's business (horizon.py).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

from ..data.snapshot import Snapshot, SnapshotStore
from ..predictions.types import iso, utc
from ..provenance import stable_hash

STAMP_NAME = "serving/window_stamp.json"
STAMP_VERSION = 1


class WindowSnapshotError(RuntimeError):
    """The Phase 1 state is not fit to snapshot (no validation, tables changed since it, validation errors)."""


def build_stamp(raw_manifest: dict, checks_path: Path | None, now: datetime) -> dict:
    """What the stamp records: when, which raw copies (by hash) and how much of the source-check log existed at that moment."""
    log = Path(checks_path) if checks_path else None
    data = log.read_bytes() if log is not None and log.is_file() else b""
    return {"version": STAMP_VERSION, "purpose": "serving window snapshot: dates this snapshot; carries no per-record availability information",
            "stamped_at": iso(utc(now)), "n_raw_files": len(raw_manifest), "raw_manifest_hash": stable_hash(dict(sorted(raw_manifest.items())), 16),
            "source_checks": {"lines": data.count(b"\n"), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}


def create_window_snapshot(store: SnapshotStore, files: dict, *, raw_manifest: dict, checks_path: Path | None, base_source: dict, note: str,
                           stage_dir: Path, now: datetime) -> Snapshot:
    """Snapshot `files` (the Phase 1 tables, unchanged) together with a stamp file made at `now`. `stage_dir` holds the stamp until the store copies it."""
    stamp = build_stamp(raw_manifest, checks_path, now)
    stage = Path(stage_dir)
    stage.mkdir(parents=True, exist_ok=True)
    p = stage / "window_stamp.json"
    p.write_text(json.dumps(stamp, indent=1, sort_keys=True) + "\n")
    source = {**base_source, "kind": "phase1_processed", "raw_sha256": dict(sorted(raw_manifest.items())),
              "serving_window": {"stamp_name": STAMP_NAME, "stamped_at": stamp["stamped_at"], "source_checks_sha256": stamp["source_checks"]["sha256"]}}
    return store.create({**files, STAMP_NAME: p}, note=note, source=source)


def is_window_snapshot(snap: Snapshot) -> bool:
    return STAMP_NAME in snap.files and bool((snap.source or {}).get("serving_window"))


def phase1_inputs(dcfg) -> tuple[dict, dict, dict]:
    """(files, raw_manifest, base_source) exactly as `nflpred data snapshot` would use them, under the same preconditions: a validation on record,
    the tables unchanged since it, and the validation free of errors. Raises WindowSnapshotError otherwise."""
    from ..data.build import load_state
    from ..data.schema import table_path
    from ..data.tables import registry
    from ..data.validate import _raw_manifest
    if not dcfg.validation_status.exists():
        raise WindowSnapshotError("no validation on record; run: python -m nflpred data validate")
    status = json.loads(dcfg.validation_status.read_text())
    current = {n: t["sha256"] for n, t in load_state(dcfg)["tables"].items()}
    if status.get("table_sha256") != current:
        raise WindowSnapshotError("tables changed since the last validation; run: python -m nflpred data validate")
    if not status.get("ok"):
        raise WindowSnapshotError("the last validation has ERRORs; snapshot refused")
    files = {f"{s.group}/{s.name}.csv.gz": table_path(dcfg.market_dir if s.group == "market" else dcfg.core_dir, s) for s in registry.ALL_SCHEMAS}
    base = {"validation_report": status["report"], "validated_at": status["validated_at"], "depth_charts_2025plus": status["depth_charts_2025plus"],
            "data_config_hash": dcfg.hash()}
    return files, dict(sorted(_raw_manifest(dcfg).items())), base
