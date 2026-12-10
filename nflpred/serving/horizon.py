"""A durable, content-hashed record of a snapshot's data horizon: `experiments/serving/horizons/<snapshot_id>.json`.

The horizon of a snapshot is the latest `fetched_at` among the raw files it was built from. Those fetch times live in sidecars next to the
raw files in `data/` (git-ignored), and a later `nflpred data update` replaces the raw files, after which the old snapshot's fetch times can no
longer be read. The horizon file freezes them while they still match the snapshot's manifest, so every older snapshot stays usable as an input
(and as a schedule witness) after the data is refreshed.

Deriving the file REFUSES unless every sidecar's `sha256` equals the hash the manifest recorded for that raw file (`source.raw_sha256`): a
fetch time that belongs to a different file than the snapshot's copy is never accepted. Once written the file is verified on every read
(content hash, manifest binding, per-file hashes) and is committed to git, so changing it later shows up in history.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from ..data.snapshot import SnapshotStore
from ..predictions.types import iso, utc
from ..provenance import stable_hash

FILE_VERSION = 1


class HorizonError(RuntimeError):
    """The snapshot's data horizon cannot be established or no longer verifies."""


def horizon_path(horizon_dir: Path, snapshot_id: str) -> Path:
    return Path(horizon_dir) / f"{snapshot_id}.json"


def _content_hash(doc: dict) -> str:
    return stable_hash({k: v for k, v in doc.items() if k != "content_hash"}, 16)


def derive(store: SnapshotStore, snapshot_id: str, raw_dir: Path, *, derived_at: datetime) -> dict:
    """Read the sidecars now and return the horizon document. Raises HorizonError unless they still match the snapshot."""
    snap = store.load(snapshot_id)
    problems = store.verify(snapshot_id)
    if problems:
        raise HorizonError(f"{snapshot_id}: " + "; ".join(problems))
    raw = (snap.source or {}).get("raw_sha256")
    if not raw:
        raise HorizonError(f"{snapshot_id} records no raw-file hashes (source.raw_sha256): its data horizon cannot be established")
    files = {}
    for key, sha in sorted(raw.items()):
        side = Path(raw_dir) / (key + ".meta.json")
        if not side.is_file():
            raise HorizonError(f"{snapshot_id}: no fetch sidecar for raw file {key!r}")
        meta = json.loads(side.read_text())
        if meta.get("sha256") != sha:
            raise HorizonError(f"{snapshot_id}: raw file {key!r} has been replaced since the snapshot (sidecar hash differs); "
                               "the fetch time of the snapshot's copy is unknown")
        files[key] = {"sha256": sha, "fetched_at": iso(utc(meta["fetched_at"])), "fetch_kind": str(meta.get("fetch_kind", "unknown"))}
    created, horizon = utc(snap.created_at), max(utc(v["fetched_at"]) for v in files.values())
    if horizon > created:
        raise HorizonError(f"{snapshot_id}: data horizon {iso(horizon)} is after the snapshot's creation {iso(created)}")
    doc = {"version": FILE_VERSION, "snapshot_id": snapshot_id, "snapshot_created_at": iso(created), "data_horizon": iso(horizon),
           "raw_manifest_hash": stable_hash(raw, 16), "n_raw_files": len(files), "raw": files, "derived_at": iso(derived_at),
           "note": "data_horizon bounds what the snapshot can contain; it dates no individual record (initial_load fetch times are never evidence)"}
    doc["content_hash"] = _content_hash(doc)
    return doc


def verify(doc: dict, store: SnapshotStore, snapshot_id: str) -> None:
    """Raise HorizonError unless `doc` is intact and still describes the snapshot's manifest."""
    if doc.get("version") != FILE_VERSION or doc.get("snapshot_id") != snapshot_id:
        raise HorizonError(f"horizon file does not describe {snapshot_id}")
    if doc.get("content_hash") != _content_hash(doc):
        raise HorizonError(f"horizon file for {snapshot_id} fails its content hash (edited?)")
    snap = store.load(snapshot_id)
    raw = (snap.source or {}).get("raw_sha256") or {}
    if doc["raw_manifest_hash"] != stable_hash(raw, 16) or {k: v["sha256"] for k, v in doc["raw"].items()} != dict(raw):
        raise HorizonError(f"horizon file for {snapshot_id} does not match the snapshot manifest's raw-file hashes")
    if utc(doc["snapshot_created_at"]) != utc(snap.created_at):
        raise HorizonError(f"horizon file for {snapshot_id} disagrees with the manifest's creation time")
    if utc(doc["data_horizon"]) != max(utc(v["fetched_at"]) for v in doc["raw"].values()) or utc(doc["data_horizon"]) > utc(snap.created_at):
        raise HorizonError(f"horizon file for {snapshot_id} has an inconsistent data horizon")


def load(horizon_dir: Path, store: SnapshotStore, snapshot_id: str) -> dict | None:
    p = horizon_path(horizon_dir, snapshot_id)
    if not p.is_file():
        return None
    doc = json.loads(p.read_text())
    verify(doc, store, snapshot_id)
    return doc


def ensure(horizon_dir: Path, store: SnapshotStore, snapshot_id: str, raw_dir: Path, *, now: datetime) -> tuple[dict, bool]:
    """The verified horizon document, deriving and saving it first if none exists. Returns (document, created_now)."""
    doc = load(horizon_dir, store, snapshot_id)
    if doc is not None:
        return doc, False
    doc = derive(store, snapshot_id, raw_dir, derived_at=now)
    verify(doc, store, snapshot_id)
    p = horizon_path(horizon_dir, snapshot_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return doc, True
