"""Walk-forward evaluation for continuous targets (margin, total, team score). Phase 2's secondary outputs.

Same discipline as the classifier path: only authorised seasons, train on seasons < S, per-game losses so any
interval can be bootstrapped, market features refused, oracle features refused unless the spec is diagnostic-only.
The classifier path in walkforward.py/runner.py is untouched.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..models.base import MARKET_PATTERN, MarketLeakError, market_features
from ..provenance import stable_hash
from . import calibration as C
from .bootstrap import mean_ci
from .splits import ScoredSeasons, SplitError, _TOKEN

ORACLE_PATTERN = re.compile(r"^oracle_")


class OracleLeakError(AssertionError):
    pass


def oracle_features(features) -> list[str]:
    return [f for f in features if ORACLE_PATTERN.search(f)]


@dataclass(frozen=True)
class RegressionSpec:
    name: str
    version: str
    features: tuple[str, ...]
    factory: Callable[[], Any]        # estimator with fit/predict; optional predict_sigma(X)
    target: str = "margin"
    description: str = ""
    diagnostic_only: bool = False     # may use oracle_* columns; can never be promoted

    @property
    def uses_market(self) -> bool:
        return bool(market_features(self.features))

    def describe(self) -> dict:
        return {"name": self.name, "version": self.version, "features": list(self.features), "target": self.target,
                "estimator": repr(self.factory()), "uses_market": self.uses_market, "diagnostic_only": self.diagnostic_only,
                "oracle_features": oracle_features(self.features), "description": self.description}

    def spec_hash(self) -> str:
        d = self.describe()
        d.pop("description")
        return stable_hash(d, 16)


def assert_regression_allowed(spec: RegressionSpec) -> None:
    if spec.uses_market:
        raise MarketLeakError(f"{spec.name} uses market features {market_features(spec.features)}")
    if oracle_features(spec.features) and not spec.diagnostic_only:
        raise OracleLeakError(f"{spec.name} uses oracle features {oracle_features(spec.features)} but is not diagnostic_only")


def walk_forward_regression(df: pd.DataFrame, spec: RegressionSpec, scored: ScoredSeasons, *,
                            row_filter: Callable[[pd.DataFrame], pd.Series] | None = None) -> pd.DataFrame:
    if not isinstance(scored, ScoredSeasons) or scored._token is not _TOKEN:
        raise TypeError("seasons must be authorised via Splits.authorize()")
    assert_regression_allowed(spec)
    d = df if row_filter is None else df[row_filter(df)]
    d = d[d[spec.target].notna()]
    feats = list(spec.features)
    parts = []
    for s in scored.seasons:
        train, test = d[d["season"] < s], d[d["season"] == s]
        if train.empty or test.empty:
            raise SplitError(f"season {s}: need both prior-season training data and games to score")
        model = spec.factory()
        model.fit(train[feats], train[spec.target])
        sigma = model.predict_sigma(test[feats]) if hasattr(model, "predict_sigma") else np.full(len(test), np.nan)
        parts.append(pd.DataFrame({"game_id": test["game_id"].to_numpy(), "season": s, "week": test["week"].to_numpy(),
                                   "y": test[spec.target].to_numpy(dtype=float), "yhat": np.asarray(model.predict(test[feats]), dtype=float),
                                   "sigma": np.asarray(sigma, dtype=float)}))
    return pd.concat(parts, ignore_index=True)


def cluster_keys(pred: pd.DataFrame) -> np.ndarray:
    return (pred["season"].astype(str) + "-" + pred["week"].astype(str)).to_numpy()


def squared_error_per_game(pred: pd.DataFrame) -> np.ndarray:
    return (pred["y"].to_numpy() - pred["yhat"].to_numpy()) ** 2


def summarize_regression(pred: pd.DataFrame, *, n_boot: int, level: float, seed: int) -> dict:
    groups = cluster_keys(pred)
    se = squared_error_per_game(pred)
    ci = mean_ci(se, groups, n_boot=n_boot, level=level, seed=seed)
    out = {"n": int(len(pred)),
           "rmse": {"value": float(np.sqrt(ci["value"])), "ci_low": float(np.sqrt(ci["ci_low"])), "ci_high": float(np.sqrt(ci["ci_high"])), "level": level},
           "mae": mean_ci(np.abs(pred["y"] - pred["yhat"]).to_numpy(), groups, n_boot=n_boot, level=level, seed=seed),
           "bias": float((pred["yhat"] - pred["y"]).mean())}
    if pred["sigma"].notna().all():
        nll = C.gaussian_nll_per_game(pred["y"], pred["yhat"], pred["sigma"])
        crps = C.gaussian_crps_per_game(pred["y"], pred["yhat"], pred["sigma"])
        out["gaussian_nll"] = mean_ci(nll, groups, n_boot=n_boot, level=level, seed=seed)
        out["gaussian_crps"] = mean_ci(crps, groups, n_boot=n_boot, level=level, seed=seed)
        out["interval_coverage"] = C.interval_coverage(pred["y"], pred["yhat"], pred["sigma"])
    out["per_season"] = {str(s): {"n": int(len(g)), "rmse": float(np.sqrt(np.mean((g.y - g.yhat) ** 2))), "bias": float((g.yhat - g.y).mean())}
                         for s, g in pred.groupby("season")}
    return out


class GaussianLinear:
    """Ridge regression for a continuous target with a constant residual spread: predict -> mean, predict_sigma -> sigma.

    sigma is the training residual standard deviation, corrected for the fitted parameters; features are standardised
    inside the model, and missing values are median-imputed from the TRAINING rows only (never filled with zero)."""

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def __repr__(self) -> str:
        return f"GaussianLinear(alpha={self.alpha})"

    def fit(self, X: pd.DataFrame, y):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        self._imp, self._sc, self._m = SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=self.alpha)
        Z = self._sc.fit_transform(self._imp.fit_transform(X))
        self._m.fit(Z, y)
        resid = np.asarray(y, dtype=float) - self._m.predict(Z)
        dof = max(len(resid) - Z.shape[1] - 1, 1)
        self._sigma = float(np.sqrt((resid ** 2).sum() / dof))
        return self

    def _z(self, X):
        return self._sc.transform(self._imp.transform(X))

    def predict(self, X):
        return self._m.predict(self._z(X))

    def predict_sigma(self, X):
        return np.full(len(X), self._sigma)
