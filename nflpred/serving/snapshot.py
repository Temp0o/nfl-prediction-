"""Read a Phase 1 snapshot for prediction: its creation time, its data horizon, and its tables (read from the snapshot's own verified blobs).

`data_horizon` bounds what the snapshot can CONTAIN. For a version 2 horizon file it is the EARLIEST per-source verification time (see
`horizon.py`); for a legacy version 1 file it is only the latest fetch time and is labelled so (`horizon_basis`). It is never used to date a
record: a raw file's first fetch (`initial_load`) or a later unchanged confirmation says nothing about when its rows first existed.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..data.schema import read_table
from ..data.snapshot import SnapshotError, SnapshotStore
from ..data.tables import registry
from ..predictions.types import utc
from . import horizon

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
    horizon_basis: str = horizon.BASIS_LATEST_FETCH       # "all_sources_verified" (version 2 horizon file) or "latest_fetch" (legacy version 1)
    latest_fetch: datetime | None = None

    @property
    def horizon_verified(self) -> bool:
        """True only when `data_horizon` is the earliest per-source verification time (a version 2 horizon file). A legacy snapshot's horizon is just
        its latest fetch, which proves nothing about the sources that were not refetched: such a snapshot can serve provisional entries only."""
        return self.horizon_basis == horizon.BASIS_ALL_VERIFIED


def read_snapshot_info(store: SnapshotStore, snapshot_id: str, raw_dir: Path, horizon_dir: Path, *, now: datetime) -> SnapshotInfo:
    """The snapshot's creation time and data horizon, from its durable horizon file (derived from the sidecars on first use, while they
    still match the manifest). Raises SnapshotUnusable when the horizon cannot be established or no longer verifies."""
    try:
        doc, _ = horizon.ensure(horizon_dir, store, snapshot_id, raw_dir, now=now)
    except (horizon.HorizonError, SnapshotError) as e:
        raise SnapshotUnusable(str(e)) from e
    snap = store.load(snapshot_id)
    kinds: dict = {}
    for v in doc["raw"].values():
        kinds[v["fetch_kind"]] = kinds.get(v["fetch_kind"], 0) + 1
    return SnapshotInfo(snapshot_id, utc(doc["snapshot_created_at"]), utc(doc["data_horizon"]), int(doc["n_raw_files"]), kinds, snap.note,
                        str((snap.source or {}).get("kind", "")), horizon.basis_of(doc),
                        utc(doc["latest_fetch"]) if "latest_fetch" in doc else utc(doc["data_horizon"]))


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
