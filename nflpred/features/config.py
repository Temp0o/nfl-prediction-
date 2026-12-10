"""Phase 2 settings (config/phase2.toml), kept apart from the Phase 0 config on purpose."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from ..config import REPO_ROOT, ConfigError
from ..provenance import stable_hash

PHASE2_CONFIG = REPO_ROOT / "config" / "phase2.toml"

WINDOW_NAMES = ("tune", "confirm", "validation", "contaminated")


@dataclass(frozen=True)
class Phase2Cfg:
    raw: dict

    # -- windows
    def window(self, name: str) -> tuple[int, int]:
        a, b = self.raw["windows"][name]
        return int(a), int(b)

    def seasons(self, name: str) -> list[int]:
        a, b = self.window(name)
        return list(range(a, b + 1))

    @property
    def live_start(self) -> int:
        return int(self.raw["windows"]["live_start"])

    @property
    def max_validation_candidates(self) -> int:
        return int(self.raw["windows"]["max_validation_candidates"])

    def window_of(self, season: int) -> str:
        """Label of a season: warmup | tune | confirm | validation | contaminated | live."""
        for name in WINDOW_NAMES:
            a, b = self.window(name)
            if a <= season <= b:
                return name
        return "live" if season >= self.live_start else "warmup"

    # -- availability
    @property
    def score_delays(self) -> tuple[float, ...]:
        return tuple(float(h) for h in self.raw["availability"]["score_delay_hours_sensitivity"])

    @property
    def fast_end_basis(self) -> str:
        return self.raw["availability"]["score_fast_path_end_basis"]

    @property
    def fast_result_basis(self) -> str:
        return self.raw["availability"]["score_fast_path_result_basis"]

    # -- inference / screening
    @property
    def inference(self) -> dict:
        return self.raw["inference"]

    @property
    def screening_family(self) -> tuple[str, ...]:
        return tuple(self.raw["screening"]["family"])

    def hash(self) -> str:
        return stable_hash(self.raw, 12)


def load_phase2_config(path: str | Path | None = None) -> Phase2Cfg:
    path = Path(path) if path else PHASE2_CONFIG
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    cfg = Phase2Cfg(raw)
    tune, conf, val, con = (cfg.window(n) for n in WINDOW_NAMES)
    if not (tune[1] + 1 == conf[0] and conf[1] + 1 == val[0] and val[1] + 1 == con[0] and con[1] + 1 == cfg.live_start):
        raise ConfigError("Phase 2 windows must be contiguous: tune, confirm, validation, contaminated, then live_start")
    fam = cfg.screening_family
    if len(set(fam)) != len(fam):
        raise ConfigError("duplicate entries in the screening family")
    return cfg
