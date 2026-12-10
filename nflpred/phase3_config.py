"""Phase 3 settings (config/phase3.toml): constants only, kept apart from the Phase 0 and Phase 2 configs on purpose."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from .config import REPO_ROOT, ConfigError
from .provenance import stable_hash

PHASE3_CONFIG = REPO_ROOT / "config" / "phase3.toml"

BASES = ("rule_event_lag", "rule_event_lag_estimated", "source_timestamp", "observed_live", "schedule_witnessed",
         "initial_load_backfill", "none")


@dataclass(frozen=True)
class Phase3Cfg:
    raw: dict

    @property
    def final_minutes_before_kickoff(self) -> int:
        return int(self.raw["status"]["final_minutes_before_kickoff"])

    @property
    def allowed_official_bases(self) -> frozenset[str]:
        return frozenset(self.raw["availability"]["allowed_official_bases"])

    @property
    def never_evidence(self) -> frozenset[str]:
        return frozenset(self.raw["availability"]["never_evidence"])

    @property
    def live_first_season(self) -> int:
        return int(self.raw["live_training"]["first_season"])

    @property
    def family(self) -> tuple[str, ...]:
        return tuple(self.raw["family"]["comparisons"])

    def hash(self) -> str:
        return stable_hash(self.raw, 12)


def load_phase3_config(path: str | Path | None = None) -> Phase3Cfg:
    path = Path(path) if path else PHASE3_CONFIG
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    cfg = Phase3Cfg(raw)
    allowed, never = cfg.allowed_official_bases, cfg.never_evidence
    if allowed & never:
        raise ConfigError(f"bases cannot be both allowed and never evidence: {sorted(allowed & never)}")
    unknown = (allowed | never) - set(BASES)
    if unknown:
        raise ConfigError(f"unknown availability bases {sorted(unknown)}; the registry is closed: {BASES}")
    if "initial_load_backfill" not in never or "none" not in never:
        raise ConfigError("initial_load_backfill and none must always be listed as never evidence")
    fam = cfg.family
    if len(set(fam)) != len(fam):
        raise ConfigError("duplicate comparisons in the Phase 3 family")
    return cfg
