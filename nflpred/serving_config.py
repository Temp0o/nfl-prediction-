"""Operational switches (config/serving.toml): model roles and the official-issuance hold. Read-only at run time."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from .config import REPO_ROOT, ConfigError
from .provenance import stable_hash

SERVING_CONFIG = REPO_ROOT / "config" / "serving.toml"
ROLES = ("primary", "shadow")


@dataclass(frozen=True)
class ServingCfg:
    raw: dict

    @property
    def primary_model(self) -> str:
        return str(self.raw["roles"]["primary_model"])

    @property
    def shadow_models(self) -> tuple[str, ...]:
        return tuple(self.raw["roles"]["shadow_models"])

    @property
    def official_enabled(self) -> bool:
        return self.raw["issuance"]["official_enabled"]

    @property
    def write_tolerance_seconds(self) -> int:
        return int(self.raw["issuance"]["write_tolerance_seconds"])

    @property
    def ledger_dir(self) -> Path:
        return REPO_ROOT / self.raw["ledger"]["dir"]

    def ledger_file(self, role: str) -> Path:
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        return self.ledger_dir / f"{role}.jsonl"

    def role_of(self, model_name: str) -> str | None:
        """The only role a model name may carry, or None if it is not a registered name at all."""
        if model_name == self.primary_model:
            return "primary"
        return "shadow" if model_name in self.shadow_models else None

    def hash(self) -> str:
        return stable_hash(self.raw, 12)


def load_serving_config(path: str | Path | None = None) -> ServingCfg:
    with open(Path(path) if path else SERVING_CONFIG, "rb") as f:
        raw = tomllib.load(f)
    cfg = ServingCfg(raw)
    try:
        primary, shadows = cfg.primary_model, cfg.shadow_models
        enabled, tol = cfg.official_enabled, cfg.write_tolerance_seconds
        cfg.ledger_dir
    except KeyError as e:
        raise ConfigError(f"config/serving.toml is missing {e}") from e
    if not primary or not all(isinstance(s, str) and s for s in shadows):
        raise ConfigError("roles must name one primary model and a list of shadow model names")
    if primary in shadows or len(set(shadows)) != len(shadows):
        raise ConfigError("a model cannot hold two roles, and shadow models cannot repeat")
    if not isinstance(enabled, bool):
        raise ConfigError("official_enabled must be a boolean")
    if not 0 < tol <= 600:
        raise ConfigError("write_tolerance_seconds must be between 1 and 600")
    if Path(raw["ledger"]["dir"]).is_absolute() or ".." in Path(raw["ledger"]["dir"]).parts:
        raise ConfigError("the ledger directory must be inside the repository")
    return cfg
