"""ModelSpec: a fully described, hashable, reproducible model definition.

Market separation: a spec that uses any betting-market feature is flagged `uses_market`. The independent
model must never do so; `assert_independent` enforces it. Market-aware models exist only as benchmarks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from ..provenance import stable_hash

MARKET_PATTERN = re.compile(r"(spread|moneyline|total_line|market|vegas|odds)", re.IGNORECASE)


class MarketLeakError(AssertionError):
    pass


def market_features(features) -> list[str]:
    return [f for f in features if MARKET_PATTERN.search(f)]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    version: str
    features: tuple[str, ...]
    factory: Callable[[], Any]  # returns a fresh sklearn-style estimator with predict_proba
    description: str = ""

    @property
    def uses_market(self) -> bool:
        return bool(market_features(self.features))

    def build(self):
        return self.factory()

    def describe(self) -> dict:
        return {"name": self.name, "version": self.version, "features": list(self.features),
                "estimator": repr(self.factory()), "uses_market": self.uses_market,
                "market_features": market_features(self.features), "description": self.description}

    def spec_hash(self) -> str:
        d = self.describe()
        d.pop("description")
        return stable_hash(d, 16)


def assert_independent(spec: ModelSpec) -> None:
    if spec.uses_market:
        raise MarketLeakError(f"{spec.name} uses market features {market_features(spec.features)} "
                              "and cannot be used as the independent model")
