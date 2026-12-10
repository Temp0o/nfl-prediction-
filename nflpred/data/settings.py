"""Phase 1 data-layer settings (config/data.toml), kept apart from the Phase 0 config on purpose."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from ..config import REPO_ROOT, Config
from ..provenance import stable_hash

DATA_CONFIG = REPO_ROOT / "config" / "data.toml"


@dataclass(frozen=True)
class DataCfg:
    raw: dict
    root: Path  # data/v1

    # -- layout
    @property
    def raw_dir(self) -> Path: return self.root / "raw"
    @property
    def superseded_dir(self) -> Path: return self.raw_dir / "_superseded"
    @property
    def ingest_log(self) -> Path: return self.raw_dir / "_ingest_log.jsonl"
    @property
    def source_checks(self) -> Path: return self.raw_dir / "_source_checks.jsonl"
    @property
    def ledger_dir(self) -> Path: return self.raw_dir / "_first_seen"
    @property
    def core_dir(self) -> Path: return self.root / "processed" / "core"
    @property
    def market_dir(self) -> Path: return self.root / "processed" / "market"
    @property
    def parts_dir(self) -> Path: return self.root / "processed" / "_parts"
    @property
    def build_state(self) -> Path: return self.root / "processed" / "_build_state.json"
    @property
    def features_dir(self) -> Path: return self.root / "features"
    @property
    def reports_dir(self) -> Path: return self.root / "reports"
    @property
    def validation_status(self) -> Path: return self.root / "processed" / "_validation_status.json"

    # -- values
    def section(self, name: str) -> dict: return self.raw[name]

    @property
    def result_buffer_hours(self) -> float: return float(self.raw["result_availability"]["buffer_hours_after_game_end"])
    @property
    def fallback_game_hours(self) -> float: return float(self.raw["result_availability"]["fallback_game_duration_hours"])
    @property
    def estimated_kickoff_fallback_hours(self) -> float: return float(self.raw["result_availability"]["estimated_kickoff_fallback_hours"])
    @property
    def min_game_hours(self) -> float: return float(self.raw["result_availability"]["min_plausible_game_hours"])
    @property
    def max_game_hours(self) -> float: return float(self.raw["result_availability"]["max_plausible_game_hours"])
    @property
    def injury_verified_seasons(self) -> tuple[int, int]: return tuple(self.raw["injuries"]["verified_timestamp_seasons"])
    @property
    def depth_timestamped_from(self) -> int: return int(self.raw["depth_charts"]["timestamped_from_season"])

    def hash(self) -> str:
        return stable_hash(self.raw, 12)


def load_data_cfg(cfg: Config, path: str | Path | None = None) -> DataCfg:
    path = Path(path) if path else DATA_CONFIG
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    root = Path(raw["layout"]["root"])
    root = root if root.is_absolute() else cfg.paths.root / root
    return DataCfg(raw=raw, root=root)
