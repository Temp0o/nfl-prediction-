"""Build processed tables from raw files: incremental, deterministic, and keyed by input content.

Two levels of caching:
  * play-by-play is aggregated per season into `_parts/` (keyed by the raw file's sha256, the transform version and
    the play-definition settings), so a nightly refresh of one season re-aggregates one season;
  * every other table is rebuilt wholesale, but skipped when the hashes of all its inputs (raw files and upstream
    tables) are unchanged.

Output is deterministic (sorted rows, fixed gzip header), so an incremental build is byte-identical to a full one.
This is tested.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from ..config import Config
from ..provenance import sha256_file, stable_hash, utc_now_iso
from . import download, ledger
from .schema import TableSchema, read_table, table_path, write_table
from .settings import DataCfg
from .tables import assemble, dims, games, pbp

BUILD_VERSION = "build-1"


# ---------------------------------------------------------------------- state
def load_state(dcfg: DataCfg) -> dict:
    if dcfg.build_state.exists():
        return json.loads(dcfg.build_state.read_text())
    return {"pbp_parts": {}, "tables": {}}


def save_state(dcfg: DataCfg, state: dict) -> None:
    dcfg.build_state.parent.mkdir(parents=True, exist_ok=True)
    dcfg.build_state.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def file_sha(p: Path) -> str:
    meta = download.read_sidecar(p)
    return meta["sha256"] if meta and meta.get("sha256") else sha256_file(p)


def raw_files(dcfg: DataCfg, source: str, pattern: str) -> dict[int, Path]:
    """season -> raw file for a per-season source, from the files actually on disk."""
    out = {}
    d = dcfg.raw_dir / source
    if d.exists():
        for p in sorted(d.iterdir()):
            m = re.fullmatch(pattern, p.name)
            if m:
                out[int(m.group(1))] = p
    return out


PBP_PATTERN = r"play_by_play_(\d{4})\.csv\.gz"


@dataclass
class Step:
    name: str
    schema: TableSchema
    path: Path
    sha256: str
    rebuilt: bool
    _cache: pd.DataFrame | None = None

    def load(self) -> pd.DataFrame:
        if self._cache is None:
            self._cache = read_table(self.path, self.schema)
        return self._cache


def _step(state: dict, name: str, schema: TableSchema, out_dir: Path, inputs: dict,
          builder: Callable[[], pd.DataFrame], full: bool) -> Step:
    path = table_path(out_dir, schema)
    key = stable_hash({"build": BUILD_VERSION, "inputs": inputs})
    prev = state["tables"].get(name)
    if not full and path.exists() and prev and prev.get("key") == key and prev.get("sha256") == sha256_file(path):
        return Step(name, schema, path, prev["sha256"], False)
    df = write_table(builder(), schema, path)
    sha = sha256_file(path)
    state["tables"][name] = {"key": key, "sha256": sha, "rows": int(len(df)), "built_at": utc_now_iso()}
    return Step(name, schema, path, sha, True, df)


# ---------------------------------------------------------------------- play-by-play parts
def _part_path(dcfg: DataCfg, schema: TableSchema, season: int) -> Path:
    return dcfg.parts_dir / schema.name / f"{season}.csv.gz"


def build_pbp_parts(cfg: Config, dcfg: DataCfg, state: dict, full: bool, log=print) -> list[int]:
    files = raw_files(dcfg, "pbp", PBP_PATTERN)
    play_cfg = stable_hash(dcfg.section("play_definitions"), 12)
    rebuilt = []
    for season, path in files.items():
        key = stable_hash({"sha": file_sha(path), "transform": pbp.TRANSFORM_VERSION, "play": play_cfg})
        have = all(_part_path(dcfg, s, season).exists() for s in (pbp.TEAM_GAME_PART, pbp.QB_GAME_PART, pbp.PBP_GAME_SCHEMA))
        if not full and have and state["pbp_parts"].get(str(season), {}).get("key") == key:
            continue
        off, qb, game = pbp.aggregate_season(pbp.read_pbp(path), dcfg)
        for schema, df in ((pbp.TEAM_GAME_PART, off), (pbp.QB_GAME_PART, qb), (pbp.PBP_GAME_SCHEMA, game)):
            write_table(df, schema, _part_path(dcfg, schema, season))
        state["pbp_parts"][str(season)] = {"key": key, "rows_team_game": int(len(off)), "built_at": utc_now_iso()}
        rebuilt.append(season)
        log(f"  pbp {season}: {len(game)} games, {len(off)} team-games, {len(qb)} qb-games")
    for gone in set(state["pbp_parts"]) - {str(s) for s in files}:
        state["pbp_parts"].pop(gone)  # a raw file disappeared; its part is no longer an input
    return rebuilt


def read_parts(dcfg: DataCfg, schema: TableSchema, state: dict) -> pd.DataFrame:
    frames = [read_table(_part_path(dcfg, schema, int(s)), schema) for s in sorted(state["pbp_parts"], key=int)]
    return pd.concat(frames, ignore_index=True) if frames else schema.empty()


def parts_hash(state: dict) -> str:
    return stable_hash({s: v["key"] for s, v in sorted(state["pbp_parts"].items())})


# ---------------------------------------------------------------------- orchestration
def build_all(cfg: Config, dcfg: DataCfg, full: bool = False, log=print) -> int:
    from .tables import registry  # late import: registry pulls in every table module

    if not (dcfg.raw_dir / "pbp").exists():
        log("no raw data found; run: python -m nflpred data update")
        return 2
    state = load_state(dcfg)
    log(f"building (full={full}) ...")
    rebuilt_seasons = build_pbp_parts(cfg, dcfg, state, full, log)
    save_state(dcfg, state)
    steps = registry.build_tables(cfg, dcfg, state, full, log)
    save_state(dcfg, state)
    n = sum(s.rebuilt for s in steps.values())
    log(f"done: {len(rebuilt_seasons)} pbp seasons re-aggregated, {n}/{len(steps)} tables rebuilt")
    return 0


def status(cfg: Config, dcfg: DataCfg) -> int:
    from .sources import SOURCES
    for name in SOURCES:
        d = dcfg.raw_dir / name
        files = [p for p in d.iterdir() if not p.name.endswith(".meta.json")] if d.exists() else []
        mb = sum(p.stat().st_size for p in files) / 1e6
        print(f"raw/{name:14s} {len(files):3d} files {mb:8.1f} MB")
    state = load_state(dcfg)
    for name, t in sorted(state["tables"].items()):
        print(f"table {name:22s} rows={t['rows']:>9,}  built {t['built_at']}")
    sup = download.list_superseded(dcfg)
    print(f"superseded raw versions retained: {sum(len(v) for v in sup.values())}")
    return 0
