"""First-seen ledgers: our own record of *when we first saw* something that the source does not timestamp.

This is the only legitimate way to give live data an availability time. It is written at download time by
diffing a replacement raw file against the version it replaced, and it only ever records observations from a
*refresh*. The first copy of a file (`initial_load`) is not ledgered: we cannot know when that data first existed,
and we never invent it.

Two ledgers (append-only JSON lines under data/v1/raw/_first_seen/):
  pbp_games     one line per game_id that first appeared in a refresh
  injury_rows   one line per injury-report row *version* (key + content hash) that first appeared in a refresh,
                with the full row so that earlier versions remain reconstructable
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..provenance import stable_hash
from .settings import DataCfg
from .sources import Item

INJURY_KEY_COLS = ("season", "week", "team", "gsis_id")


def read_csv_auto(path: Path, **kw) -> pd.DataFrame:
    """read_csv that detects gzip by magic bytes (superseded files carry a version suffix, not a .gz extension)."""
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    return pd.read_csv(path, compression="gzip" if gz else None, **kw)


def _ledger_path(cfg: DataCfg, kind: str) -> Path:
    return cfg.ledger_dir / f"{kind}.jsonl"


def append(cfg: DataCfg, kind: str, rows: list[dict]) -> None:
    if not rows:
        return
    p = _ledger_path(cfg, kind)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def read(cfg: DataCfg, kind: str) -> pd.DataFrame:
    p = _ledger_path(cfg, kind)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in p.read_text().splitlines() if line.strip()])


# ---------------------------------------------------------------- injuries
def injury_row_hash(row: dict) -> str:
    """Content hash of one raw injury row. `date_modified` is excluded: it is the source's own timestamp."""
    return stable_hash({k: v for k, v in sorted(row.items()) if k != "date_modified"}, 16)


def _read_injuries_raw(path: Path) -> pd.DataFrame:
    df = read_csv_auto(path, dtype=str, keep_default_na=False)
    for c in INJURY_KEY_COLS:
        if c not in df.columns:
            raise ValueError(f"{path.name}: injury file lacks key column {c!r}")
    return df


def diff_injuries(old_path: Path, new_path: Path, fetched_at: str, source_sha: str) -> list[dict]:
    old = _read_injuries_raw(old_path)
    new = _read_injuries_raw(new_path)
    def keyed(df):
        recs = df.to_dict("records")
        return {(*(r[c] for c in INJURY_KEY_COLS), injury_row_hash(r)) for r in recs}
    seen = keyed(old)
    out = []
    for r in new.to_dict("records"):
        k = (*(r[c] for c in INJURY_KEY_COLS), injury_row_hash(r))
        if k not in seen:
            out.append({"first_seen_at": fetched_at, "fetch_kind": "refresh", "source_sha256": source_sha,
                        "row_hash": k[-1], "row": r})
    return out


# ---------------------------------------------------------------- play-by-play
def _pbp_games(path: Path) -> pd.DataFrame:
    df = read_csv_auto(path, usecols=["game_id", "play_id", "time_of_day"], dtype=str)
    g = df.groupby("game_id", sort=True).agg(n_plays=("play_id", "size"), last_time_of_day=("time_of_day", "last"))
    return g


def diff_pbp(old_path: Path, new_path: Path, fetched_at: str, source_sha: str) -> list[dict]:
    old, new = _pbp_games(old_path), _pbp_games(new_path)
    fresh = new.loc[~new.index.isin(old.index)]
    return [{"game_id": gid, "first_seen_at": fetched_at, "fetch_kind": "refresh", "source_sha256": source_sha,
             "n_plays_at_first_seen": int(r.n_plays),
             "last_play_time_at_first_seen": None if pd.isna(r.last_time_of_day) else r.last_time_of_day}
            for gid, r in fresh.iterrows()]


# ---------------------------------------------------------------- download hook
def record_refresh(cfg: DataCfg):
    """Return the `on_refresh` callback to pass to download.update_all."""
    from ..provenance import sha256_file

    def hook(item: Item, old: Path, new: Path, fetched_at: str) -> None:
        kind = item.source.ledger
        if kind is None:
            return
        sha = sha256_file(new)
        if kind == "pbp_games":
            append(cfg, "pbp_games", diff_pbp(old, new, fetched_at, sha))
        elif kind == "injury_rows":
            append(cfg, "injury_rows", diff_injuries(old, new, fetched_at, sha))
    return hook
