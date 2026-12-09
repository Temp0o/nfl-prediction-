"""Adapter around the original v0 pipeline in src/ (frozen, never edited).

Provides: (1) the v0 input/feature files as a verified snapshot, restorable from git history even though
data is no longer tracked; (2) a way to run the real v0 feature pipeline on an arbitrary frame, which is
what the leakage tests exercise.
"""
from __future__ import annotations

import contextlib
import importlib.util
import subprocess
import tempfile
import warnings
from pathlib import Path

import pandas as pd

from ..config import Config
from ..provenance import sha256_bytes
from .snapshot import Snapshot, SnapshotError, SnapshotStore

BASELINE_COMMIT = "463ef60"
SNAPSHOT_FILES = ("games_enriched.csv", "games_upcoming.csv", "features.csv", "features_upcoming.csv")
_cache: dict = {}


def legacy_module(name: str, root: Path):
    """Load src/<name>.py under a private module name (no sys.path pollution, no import-time side effects
    on warning filters)."""
    key = (str(root), name)
    if key not in _cache:
        spec = importlib.util.spec_from_file_location(f"nflpred_legacy_{name}", Path(root) / "src" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        with warnings.catch_warnings():
            spec.loader.exec_module(mod)
        _cache[key] = mod
    return _cache[key]


def snapshot_from_disk(cfg: Config, store: SnapshotStore, note: str = "") -> Snapshot:
    d = cfg.paths.data / "processed"
    return store.create({n: d / n for n in SNAPSHOT_FILES},
                        note=note or "v0 pipeline inputs and features, taken from data/processed",
                        source={"kind": "disk", "dir": "data/processed"})


def restore_from_git(cfg: Config, store: SnapshotStore, expected: dict[str, str],
                     commit: str = BASELINE_COMMIT) -> Snapshot:
    """Rebuild the v0 snapshot from git history, verifying every file against its expected SHA-256."""
    with tempfile.TemporaryDirectory() as tmp:
        files = {}
        for name in SNAPSHOT_FILES:
            out = subprocess.run(["git", "show", f"{commit}:data/processed/{name}"], cwd=cfg.paths.root,
                                 capture_output=True)
            if out.returncode != 0:
                raise SnapshotError(f"git cannot show {commit}:data/processed/{name}: {out.stderr.decode()[:200]}")
            if sha256_bytes(out.stdout) != expected[name]:
                raise SnapshotError(f"{name} at {commit} does not match the expected hash")
            path = Path(tmp) / name
            path.write_bytes(out.stdout)
            files[name] = path
        return store.create(files, note=f"v0 baseline restored from git commit {commit}",
                            source={"kind": "git", "commit": commit})


@contextlib.contextmanager
def _patched_data_dir(features_mod, directory: Path):
    old = features_mod.P
    features_mod.P = Path(directory)
    try:
        yield
    finally:
        features_mod.P = old


def build_legacy_features(frame: pd.DataFrame, root: Path, enriched_cols: list[str]) -> pd.DataFrame:
    """Run the real v0 `features.build()` on `frame` (played games have scores; unplayed have NaN)
    and return one row per game with all features."""
    f = legacy_module("features", root)
    played = frame["home_score"].notna()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out = frame.copy()
        out["gameday"] = out["gameday"].dt.strftime("%Y-%m-%d")
        out[played.to_numpy()][[c for c in enriched_cols if c in out.columns]].to_csv(tmp / "games_enriched.csv", index=False)
        out[~played.to_numpy()].to_csv(tmp / "games_upcoming.csv", index=False)
        with _patched_data_dir(f, tmp), warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.PerformanceWarning)  # legacy code is frozen; not ours to fix
            done, up = f.build()
    return pd.concat([done, up], ignore_index=True)


# Post-game columns of games_enriched (what happened IN the game). Everything else is known beforehand.
_OUTCOME_PREFIXES = ("passing_", "rushing_", "sacks_suffered", "carries", "completions", "attempts", "penalt",
                     "fumbles_lost", "turnovers", "takeaways", "yards_per", "allowed_")


def outcome_columns(enriched_columns) -> list[str]:
    cols = ["home_score", "away_score", "margin", "total_points", "tie", "home_win"]
    for c in enriched_columns:
        for side in ("home_", "away_"):
            if c.startswith(side) and c[len(side):].startswith(_OUTCOME_PREFIXES):
                cols.append(c)
    return sorted(set(c for c in cols if c in set(enriched_columns)))
