"""Read a Phase 1 snapshot for prediction: its creation time, its data horizon, and its tables (read from the snapshot's own verified blobs).

`data_horizon` = the latest `fetched_at` among the raw files the snapshot was built from. It bounds what the snapshot can CONTAIN. It is
never used to date a record: a raw file's first fetch (`initial_load`) says nothing about when its rows first existed.
"""
from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..data.schema import read_table
from ..data.snapshot import SnapshotError, SnapshotStore
from ..data.tables import registry
from ..predictions.types import utc

_SCHEMAS = {s.name: s for s in registry.ALL_SCHEMAS}


class SnapshotUnusable(RuntimeError):
    """The snapshot cannot support a prediction (missing blobs, hash drift, or no provable data horizon)."""


@dataclass(frozen=True)
class SnapshotInfo:
    snapshot_id: str
    created_at: datetime
    data_horizon: datetime
    n_raw_files: int
    raw_fetch_kinds: dict
    note: str
    kind: str


def read_snapshot_info(store: SnapshotStore, snapshot_id: str, raw_dir: Path) -> SnapshotInfo:
    snap = store.load(snapshot_id)
    problems = store.verify(snapshot_id)
    if problems:
        raise SnapshotUnusable(f"{snapshot_id}: " + "; ".join(problems))
    src = snap.source or {}
    raw = src.get("raw_sha256")
    if not raw:
        raise SnapshotUnusable(f"{snapshot_id} records no raw-file hashes (source.raw_sha256): its data horizon cannot be established")
    fetched, kinds = [], {}
    for key, sha in sorted(raw.items()):
        side = Path(raw_dir) / (key + ".meta.json")
        if not side.is_file():
            raise SnapshotUnusable(f"{snapshot_id}: no fetch sidecar for raw file {key!r}")
        meta = json.loads(side.read_text())
        if meta.get("sha256") != sha:
            raise SnapshotUnusable(f"{snapshot_id}: raw file {key!r} has been replaced since the snapshot (sidecar hash differs); "
                                   "the fetch time of the snapshot's copy is unknown")
        fetched.append(utc(meta["fetched_at"]))
        kinds[meta.get("fetch_kind", "unknown")] = kinds.get(meta.get("fetch_kind", "unknown"), 0) + 1
    created = utc(snap.created_at)
    horizon = max(fetched)
    if horizon > created:
        raise SnapshotUnusable(f"{snapshot_id}: data horizon {horizon.isoformat()} is after the snapshot's creation {created.isoformat()}")
    return SnapshotInfo(snapshot_id, created, horizon, len(raw), kinds, snap.note, str(src.get("kind", "")))


def load_tables(store: SnapshotStore, snapshot_id: str, names=("dim_game", "team_game")) -> dict[str, pd.DataFrame]:
    """Tables read from the snapshot's verified blobs (not from whatever currently sits in data/v1/processed)."""
    snap = store.load(snapshot_id)
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for n in names:
            key = f"core/{n}.csv.gz"
            if key not in snap.files:
                raise SnapshotUnusable(f"{snapshot_id} has no {key}")
            dest = Path(tmp) / f"{n}.csv.gz"
            dest.write_bytes(store.path(snapshot_id, key).read_bytes())
            out[n] = read_table(dest, _SCHEMAS[n])
    return out


def find_witness(store: SnapshotStore, current_id: str, as_of: datetime) -> tuple[str | None, pd.DataFrame | None, str]:
    """The most recent OTHER Phase 1 snapshot completed strictly before `as_of`, with its dim_game; or (None, None, reason).
    Only such a snapshot can vouch that schedule attributes held their current values at as_of."""
    as_of = utc(as_of)
    cands = []
    for m in sorted(Path(store.manifest_dir).glob("snap-*.json")):
        try:
            s = store.load(m.stem)
        except SnapshotError:
            continue
        if s.id == current_id or (s.source or {}).get("kind") != "phase1_processed" or "core/dim_game.csv.gz" not in s.files:
            continue
        if utc(s.created_at) < as_of:
            cands.append(s)
    if not cands:
        return None, None, "no_earlier_phase1_snapshot"
    for s in sorted(cands, key=lambda s: utc(s.created_at), reverse=True):
        if store.exists(s.id):
            return s.id, load_tables(store, s.id, ("dim_game",))["dim_game"], "found"
    return None, None, "earlier_snapshot_blobs_not_in_store"
