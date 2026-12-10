"""A durable, content-hashed record of a snapshot's data horizon: `experiments/serving/horizons/<snapshot_id>.json`.

Two things are kept strictly apart here and everywhere downstream:

  * HOW CURRENT THE DATA ARE (this module): when each raw source file was last verified to equal the source. A file is verified by being downloaded
    or by a later successful check that confirmed the very same copy (hash-matched) is still what the source serves (Phase 1 `_source_checks.jsonl`,
    decision D9-B).
  * WHEN A RECORD BECAME AVAILABLE (`features/provenance.py`, `features/availability.py`): a per-record `known_at` from a documented rule or a genuine
    first observation. Nothing in this module can produce, extend or replace a `known_at`, and `provenance.py` does not import this module.
    An unchanged confirmation or a first copy (`initial_load`) is never evidence that any record existed earlier than the moment it was seen.

`data_horizon` (version 2) = the EARLIEST per-source verification time: "every raw source in this snapshot was verified current at or after this
moment". It is deliberately a minimum, not a maximum. A maximum would let one freshly changed file vouch for a hundred files that were last
looked at hours earlier (a partial refresh); the minimum can only reach the final cutoff if the whole refresh did. `latest_fetch` (the maximum
fetch time) is kept for information. Version 1 files (written before D9-B, `data_horizon` = latest fetch) remain readable but are labelled
`latest_fetch` and can never support an official entry.

Deriving the file REFUSES unless every sidecar's `sha256` equals the hash the manifest recorded for that raw file. Confirmations count only if
they name that same hash, were made no later than the snapshot's creation, and used the strong method (matching ETag) or re-downloaded identical
bytes; a weaker Last-Modified+length match is recorded but never extends the horizon. Once written the file is verified on every read and is
committed to git.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from ..data.snapshot import SnapshotStore
from ..predictions.types import iso, utc
from ..provenance import stable_hash

FILE_VERSION = 2
BASIS_LATEST_FETCH = "latest_fetch"                     # version 1: the maximum fetch time (legacy; never official)
BASIS_ALL_VERIFIED = "all_sources_verified"            # version 2: the minimum per-source verification time
STRONG_UNCHANGED_METHODS = frozenset({"etag"})


class HorizonError(RuntimeError):
    """The snapshot's data horizon cannot be established or no longer verifies."""


def horizon_path(horizon_dir: Path, snapshot_id: str) -> Path:
    return Path(horizon_dir) / f"{snapshot_id}.json"


def basis_of(doc: dict) -> str:
    return BASIS_ALL_VERIFIED if doc.get("version") == 2 else BASIS_LATEST_FETCH


def _content_hash(doc: dict) -> str:
    return stable_hash({k: v for k, v in doc.items() if k != "content_hash"}, 16)


def read_checks(checks_path: Path | None) -> dict[tuple[str, str], list[dict]]:
    """Successful source checks by (key, sha256 of the confirmed copy). Unreadable lines confirm nothing and are skipped."""
    out: dict[tuple[str, str], list[dict]] = {}
    if checks_path is None or not Path(checks_path).is_file():
        return out
    for line in Path(checks_path).read_text().splitlines():
        try:
            c = json.loads(line)
            at, key, sha, result, method = utc(c["at"]), c["key"], c["sha256"], c["result"], c["method"]
        except (ValueError, KeyError, TypeError):
            continue
        if not sha or result not in ("unchanged", "same_content", "downloaded"):
            continue
        out.setdefault((key, sha), []).append({"at": at, "result": result, "method": method})
    return out


def _counts(c: dict) -> bool:
    if c["result"] == "unchanged":
        return c["method"] in STRONG_UNCHANGED_METHODS
    return True


def derive(store: SnapshotStore, snapshot_id: str, raw_dir: Path, *, derived_at: datetime, checks_path: Path | None = ...) -> dict:
    """Read the sidecars and the source-check log now and return the version 2 horizon document. Raises HorizonError unless the sidecars still
    match the snapshot. `checks_path=...` means the default `<raw_dir>/_source_checks.jsonl`."""
    if checks_path is ...:
        checks_path = Path(raw_dir) / "_source_checks.jsonl"
    snap = store.load(snapshot_id)
    problems = store.verify(snapshot_id)
    if problems:
        raise HorizonError(f"{snapshot_id}: " + "; ".join(problems))
    raw = (snap.source or {}).get("raw_sha256")
    if not raw:
        raise HorizonError(f"{snapshot_id} records no raw-file hashes (source.raw_sha256): its data horizon cannot be established")
    created = utc(snap.created_at)
    checks = read_checks(checks_path)
    files = {}
    for key, sha in sorted(raw.items()):
        side = Path(raw_dir) / (key + ".meta.json")
        if not side.is_file():
            raise HorizonError(f"{snapshot_id}: no fetch sidecar for raw file {key!r}")
        meta = json.loads(side.read_text())
        if meta.get("sha256") != sha:
            raise HorizonError(f"{snapshot_id}: raw file {key!r} has been replaced since the snapshot (sidecar hash differs); "
                               "the fetch time of the snapshot's copy is unknown")
        fetched = utc(meta["fetched_at"])
        good = [c for c in checks.get((key, sha), []) if c["at"] <= created and _counts(c)]
        newest = max(good, key=lambda c: c["at"]) if good else None
        verified = max(fetched, newest["at"]) if newest else fetched
        by = "fetch" if (newest is None or newest["at"] <= fetched) else ("unchanged_confirmation" if newest["result"] == "unchanged" else "identical_redownload")
        files[key] = {"sha256": sha, "fetched_at": iso(fetched), "fetch_kind": str(meta.get("fetch_kind", "unknown")),
                      "verified_current_at": iso(verified), "verified_by": by, "n_confirmations": len(good)}
    latest_fetch = max(utc(v["fetched_at"]) for v in files.values())
    verified_all = [utc(v["verified_current_at"]) for v in files.values()]
    horizon = min(verified_all)
    if max(verified_all) > created:
        raise HorizonError(f"{snapshot_id}: a source was verified after the snapshot was created")
    doc = {"version": FILE_VERSION, "horizon_basis": BASIS_ALL_VERIFIED, "snapshot_id": snapshot_id, "snapshot_created_at": iso(created),
           "data_horizon": iso(horizon), "latest_fetch": iso(latest_fetch), "latest_verification": iso(max(verified_all)),
           "raw_manifest_hash": stable_hash(raw, 16), "n_raw_files": len(files), "raw": files,
           "n_confirmed_after_fetch": sum(v["verified_by"] != "fetch" for v in files.values()),
           "n_fetch_only": sum(v["verified_by"] == "fetch" for v in files.values()), "derived_at": iso(derived_at),
           "note": "data_horizon = the earliest per-source verification time (every source was verified current at or after it). It bounds what the data "
                   "can contain and dates no individual record: a confirmation or an initial_load fetch is never evidence of when a record became available"}
    doc["content_hash"] = _content_hash(doc)
    return doc


def verify(doc: dict, store: SnapshotStore, snapshot_id: str) -> None:
    """Raise HorizonError unless `doc` is intact and still describes the snapshot's manifest."""
    if doc.get("version") not in (1, 2) or doc.get("snapshot_id") != snapshot_id:
        raise HorizonError(f"horizon file does not describe {snapshot_id}")
    if doc.get("content_hash") != _content_hash(doc):
        raise HorizonError(f"horizon file for {snapshot_id} fails its content hash (edited?)")
    snap = store.load(snapshot_id)
    raw = (snap.source or {}).get("raw_sha256") or {}
    if doc["raw_manifest_hash"] != stable_hash(raw, 16) or {k: v["sha256"] for k, v in doc["raw"].items()} != dict(raw):
        raise HorizonError(f"horizon file for {snapshot_id} does not match the snapshot manifest's raw-file hashes")
    created = utc(snap.created_at)
    if utc(doc["snapshot_created_at"]) != created:
        raise HorizonError(f"horizon file for {snapshot_id} disagrees with the manifest's creation time")
    fetched = [utc(v["fetched_at"]) for v in doc["raw"].values()]
    if doc["version"] == 1:
        if utc(doc["data_horizon"]) != max(fetched) or utc(doc["data_horizon"]) > created:
            raise HorizonError(f"horizon file for {snapshot_id} has an inconsistent data horizon")
        return
    ver = [utc(v["verified_current_at"]) for v in doc["raw"].values()]
    if any(v < f for v, f in zip(ver, fetched)) or max(ver) > created or doc.get("horizon_basis") != BASIS_ALL_VERIFIED:
        raise HorizonError(f"horizon file for {snapshot_id} has an inconsistent verification time")
    if utc(doc["data_horizon"]) != min(ver) or utc(doc["latest_fetch"]) != max(fetched) or utc(doc["latest_verification"]) != max(ver):
        raise HorizonError(f"horizon file for {snapshot_id} has an inconsistent data horizon")


def load(horizon_dir: Path, store: SnapshotStore, snapshot_id: str) -> dict | None:
    p = horizon_path(horizon_dir, snapshot_id)
    if not p.is_file():
        return None
    doc = json.loads(p.read_text())
    verify(doc, store, snapshot_id)
    return doc


def ensure(horizon_dir: Path, store: SnapshotStore, snapshot_id: str, raw_dir: Path, *, now: datetime,
           checks_path: Path | None = ...) -> tuple[dict, bool]:
    """The verified horizon document, deriving and saving it first if none exists. Returns (document, created_now)."""
    doc = load(horizon_dir, store, snapshot_id)
    if doc is not None:
        return doc, False
    doc = derive(store, snapshot_id, raw_dir, derived_at=now, checks_path=checks_path)
    verify(doc, store, snapshot_id)
    p = horizon_path(horizon_dir, snapshot_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return doc, True
