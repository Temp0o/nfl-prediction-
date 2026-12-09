"""The original model (v0), frozen. Feature lists and estimator settings are copied verbatim from
src/backtest.py so v0 stays a permanent, reproducible baseline. tests/golden/baseline_v0.json holds its
original numbers; a test fails if anything here drifts from them.

Do not edit to "improve" v0. New models get new modules.
"""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .base import ModelSpec

VERSION = "v0"
BASE = ["elo_diff", "rest_diff", "neutral_site", "is_playoff", "div_game", "indoor",
        "home_qb_changed", "away_qb_changed"]
QB = ["qb_diff", "qb_exp_diff", "elo_qb_diff"]
INJ = ["d_inj_out", "d_inj_out_qb", "d_inj_out_skill", "d_inj_out_ol"]
MARKET = ["market_margin"]

# The model that matters: the independent (market-free) v0 model, and its market-aware sibling.
INDEPENDENT = "v0_elo+qb_logreg"
MARKET_AWARE = "v0_elo+qb+market_logreg"
MARKET_ONLY = "v0_market_logreg"


def form_columns(columns) -> list[str]:
    """Rolling-form difference columns, in file order (legacy rule)."""
    return [c for c in columns if c.startswith("d_") and ("_ew" in c)]


def feature_sets(columns) -> dict[str, list[str]]:
    form = form_columns(columns)
    return {
        "elo": BASE,
        "elo+qb": BASE + QB,
        "elo+form": BASE + form,
        "elo+form+inj": BASE + form + INJ,
        "market": MARKET + ["neutral_site"],
        "elo+qb+market": BASE + QB + MARKET,
        "all": BASE + QB + form + INJ + MARKET,
    }


def _logreg():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.05, max_iter=2000))


def _hgb():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=250,
                                          min_samples_leaf=60, l2_regularization=5.0, random_state=0)


ESTIMATORS = {"logreg": _logreg, "hgb": _hgb}


def all_specs(columns) -> dict[str, ModelSpec]:
    """All 14 v0 configurations (7 feature sets x 2 estimators), keyed 'v0_<featureset>_<estimator>'."""
    out = {}
    for fs, feats in feature_sets(columns).items():
        for est, factory in ESTIMATORS.items():
            name = f"{VERSION}_{fs}_{est}"
            out[name] = ModelSpec(name=name, version=VERSION, features=tuple(feats), factory=factory,
                                  description=f"original model: {est} on feature set '{fs}'")
    return out


def base_rate_spec() -> ModelSpec:
    """Predicts the training home-win rate for every game (the 'always home' probability baseline)."""
    return ModelSpec(name="base_rate", version=VERSION, features=("elo_diff",),
                     factory=lambda: DummyClassifier(strategy="prior"),
                     description="constant probability = training home-win rate")
