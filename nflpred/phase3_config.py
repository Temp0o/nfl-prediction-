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
class EstimatedRule:
    """Decision D12: the conservative upper bound on when a record whose game end was only ESTIMATED could have become available."""
    max_event_hours: float
    lag_hours: float
    kickoff_slack_hours: float
    version: int = 1

    def as_dict(self) -> dict:
        return {"version": self.version, "max_event_hours": self.max_event_hours, "lag_hours": self.lag_hours,
                "kickoff_slack_hours": self.kickoff_slack_hours}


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
    def estimated_rule(self) -> EstimatedRule:
        e = self.raw["availability"]["estimated"]
        return EstimatedRule(max_event_hours=float(e["max_event_hours"]), lag_hours=float(e["lag_hours"]),
                             kickoff_slack_hours=float(e["kickoff_slack_hours"]))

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
    try:
        er = cfg.estimated_rule
    except KeyError as e:
        raise ConfigError(f"config/phase3.toml [availability.estimated] is missing {e}") from e
    if not (er.max_event_hours >= 8 and er.lag_hours >= 36 and er.kickoff_slack_hours >= 36):
        raise ConfigError("the estimated-availability bound must be at least as loose as the Phase 1 rule: max_event_hours >= 8, lag_hours >= 36, "
                          "kickoff_slack_hours >= 36")
    fam = cfg.family
    if len(set(fam)) != len(fam):
        raise ConfigError("duplicate comparisons in the Phase 3 family")
    return cfg
