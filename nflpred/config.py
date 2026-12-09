"""Typed configuration loaded from config/default.toml (stdlib tomllib, no extra dependency)."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from .provenance import stable_hash

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.toml"


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Paths:
    root: Path
    data: Path
    store: Path
    runs: Path
    experiments: Path

    @property
    def run_records(self) -> Path:
        return self.experiments / "runs"

    @property
    def manifests(self) -> Path:
        return self.experiments / "snapshots"

    @property
    def lockbox_log(self) -> Path:
        return self.experiments / "lockbox_access.jsonl"


@dataclass(frozen=True)
class SplitsCfg:
    warmup_start: int
    dev: tuple[int, int]
    validation: tuple[int, int]
    lockbox: tuple[int, int]
    live_start: int

    def __post_init__(self):
        d, v, l = self.dev, self.validation, self.lockbox
        for name, (a, b) in (("dev", d), ("validation", v), ("lockbox", l)):
            if a > b:
                raise ConfigError(f"{name} range is reversed: {a}-{b}")
        if not self.warmup_start < d[0]:
            raise ConfigError("warmup_start must come before the dev window")
        if not (d[1] + 1 == v[0] and v[1] + 1 == l[0] and l[1] + 1 == self.live_start):
            raise ConfigError("splits must be contiguous: dev, validation, lockbox, then live_start")


@dataclass(frozen=True)
class LegacyWindows:
    dev: tuple[int, int]
    holdout: tuple[int, int]

    def seasons(self, name: str) -> list[int]:
        a, b = getattr(self, name)
        return list(range(a, b + 1))


@dataclass(frozen=True)
class EvalCfg:
    seed: int
    bootstrap_n: int
    ci_level: float
    ece_bins: int


@dataclass(frozen=True)
class PromotionCfg:
    ci_level: float
    min_season_consistency: float


@dataclass(frozen=True)
class AsOfCfg:
    timezone: str
    early_weekday: int
    early_hour: int
    final_minutes_before_kickoff: int
    default_kickoff_local: str


@dataclass(frozen=True)
class Config:
    paths: Paths
    splits: SplitsCfg
    legacy: LegacyWindows
    evaluation: EvalCfg
    promotion: PromotionCfg
    asof: AsOfCfg
    raw: dict

    def hash(self) -> str:
        """Hash of everything except machine-specific paths."""
        return stable_hash({k: v for k, v in self.raw.items() if k != "paths"}, 12)


def load_config(path: str | Path | None = None, root: Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    root = Path(root) if root else REPO_ROOT
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    def rel(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else root / q

    p = raw["paths"]
    s = raw["splits"]
    lw = raw["legacy_windows"]
    return Config(
        paths=Paths(root=root, data=rel(p["data"]), store=rel(p["store"]), runs=rel(p["runs"]),
                    experiments=rel(p["experiments"])),
        splits=SplitsCfg(warmup_start=s["warmup_start"], dev=tuple(s["dev"]),
                         validation=tuple(s["validation"]), lockbox=tuple(s["lockbox"]),
                         live_start=s["live_start"]),
        legacy=LegacyWindows(dev=tuple(lw["dev"]), holdout=tuple(lw["holdout"])),
        evaluation=EvalCfg(**raw["evaluation"]),
        promotion=PromotionCfg(**raw["promotion"]),
        asof=AsOfCfg(**raw["asof"]),
        raw=raw,
    )
