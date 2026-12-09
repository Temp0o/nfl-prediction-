"""Immutable, content-addressed data snapshots.

A snapshot is a named set of files frozen by SHA-256. Blobs live in the (git-ignored) store; the small
manifest lives in git, so any run or prediction can name the exact data it used and be reproduced later.
Every read re-verifies the hash, so silent data drift is impossible.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import pandas as pd

from ..provenance import sha256_file, stable_hash, utc_now_iso


class SnapshotError(RuntimeError):
    pass


@dataclass(frozen=True)
class Snapshot:
    id: str
    files: dict  # name -> {"sha256": str, "bytes": int}
    created_at: str
    note: str = ""
    source: dict | None = None


class SnapshotStore:
    def __init__(self, store_dir: Path, manifest_dir: Path):
        self.store_dir = Path(store_dir)
        self.manifest_dir = Path(manifest_dir)

    # -- paths
    def _blob(self, sha: str) -> Path:
        return self.store_dir / sha[:2] / sha

    def _manifest(self, snap_id: str) -> Path:
        return self.manifest_dir / f"{snap_id}.json"

    # -- create / load
    def create(self, files: Mapping[str, str | Path], note: str = "", source: dict | None = None) -> Snapshot:
        """Freeze files. The id depends only on content, so re-snapshotting identical data is a no-op."""
        entries = {}
        for name, path in sorted(files.items()):
            path = Path(path)
            if not path.is_file():
                raise SnapshotError(f"cannot snapshot missing file: {path}")
            sha = sha256_file(path)
            blob = self._blob(sha)
            if not blob.exists():
                blob.parent.mkdir(parents=True, exist_ok=True)
                tmp = blob.with_suffix(".tmp")
                shutil.copyfile(path, tmp)
                tmp.replace(blob)
            entries[name] = {"sha256": sha, "bytes": path.stat().st_size}
        snap_id = "snap-" + stable_hash({n: e["sha256"] for n, e in entries.items()}, 16)
        manifest = self._manifest(snap_id)
        if manifest.exists():
            return self.load(snap_id)
        snap = Snapshot(id=snap_id, files=entries, created_at=utc_now_iso(), note=note, source=source)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"id": snap.id, "created_at": snap.created_at, "note": note,
                                        "source": source, "files": entries}, indent=2, sort_keys=True) + "\n")
        return snap

    def load(self, snap_id: str) -> Snapshot:
        manifest = self._manifest(snap_id)
        if not manifest.exists():
            raise SnapshotError(f"unknown snapshot {snap_id!r} (no manifest at {manifest})")
        m = json.loads(manifest.read_text())
        return Snapshot(id=m["id"], files=m["files"], created_at=m["created_at"],
                        note=m.get("note", ""), source=m.get("source"))

    def exists(self, snap_id: str) -> bool:
        """True only if the manifest AND every blob are present."""
        try:
            snap = self.load(snap_id)
        except SnapshotError:
            return False
        return all(self._blob(e["sha256"]).exists() for e in snap.files.values())

    # -- read / verify
    def path(self, snap_id: str, name: str) -> Path:
        """Path to a verified blob. Raises if missing or if its content no longer matches the manifest."""
        snap = self.load(snap_id)
        if name not in snap.files:
            raise SnapshotError(f"{snap_id} has no file {name!r}; has {sorted(snap.files)}")
        sha = snap.files[name]["sha256"]
        blob = self._blob(sha)
        if not blob.exists():
            raise SnapshotError(f"blob for {snap_id}/{name} missing from store ({blob})")
        if sha256_file(blob) != sha:
            raise SnapshotError(f"CORRUPT: {snap_id}/{name} does not match its recorded hash")
        return blob

    def read_csv(self, snap_id: str, name: str, **kwargs) -> pd.DataFrame:
        return pd.read_csv(self.path(snap_id, name), **kwargs)

    def verify(self, snap_id: str) -> list[str]:
        """Return a list of problems (empty means the snapshot is intact)."""
        problems = []
        snap = self.load(snap_id)
        for name, e in snap.files.items():
            blob = self._blob(e["sha256"])
            if not blob.exists():
                problems.append(f"{name}: blob missing")
            elif sha256_file(blob) != e["sha256"]:
                problems.append(f"{name}: hash mismatch")
        return problems

    def materialize(self, snap_id: str, dest: Path) -> Path:
        """Copy the snapshot's files, under their original names, into dest."""
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for name in self.load(snap_id).files:
            shutil.copyfile(self.path(snap_id, name), dest / name)
        return dest
