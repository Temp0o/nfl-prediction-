"""Phase 2 ladder: the base model B0 and B0 + exactly one feature group, as classifier and margin specifications.

Everything here sits on top of the unchanged Phase 0 machinery (`ModelSpec`, `walk_forward`) and the Phase 2 regression path.
A `LadderSpec` refuses market features outright and refuses `oracle_*` columns (actual starters) unless it is explicitly
`diagnostic_only`; a diagnostic spec is never a candidate for promotion or freezing.

B0 = v0 schedule context + Elo difference. It has NO quarterback term: v0's `*_qb_changed` flags are computed from the
ACTUAL starter and are therefore oracle information. The carry-forward expected starter, by construction, never "changes",
so its only usable content is the value of the quarterback expected to start, which enters through F9 (and F10 for
uncertainty), not through B0. See docs/PHASE2_PLAN.md, section "B0 clarification".
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..evaluation.regression import GaussianLinear, OracleLeakError, RegressionSpec, oracle_features
from ..provenance import stable_hash
from .base import MarketLeakError, ModelSpec, market_features

LADDER_VERSION = "p2.ladder.1"

B0_FEATURES = ("elo_diff", "rest_diff", "neutral_site", "is_playoff", "div_game", "indoor_prior")

# The columns of each registered group that enter a model: the matchup `edge` of every rating family (one number per family,
# in the units of the statistic), and all of the schedule columns for F8. Exposure columns (`n_*`) stay in the frame for
# diagnostics but are not model inputs, which keeps the number of free parameters small.
GROUP_FEATURES: dict[str, tuple[str, ...]] = {
    "score_ridge": ("score_margin_edge",),
    "epa_ratings": ("pass_epa_edge", "rush_epa_edge"),
    "early_down": ("pass_epa_early_edge", "rush_epa_early_edge"),
    "explosive_rates": ("pass_explosive_edge", "rush_explosive_edge"),
    "sack_rates": ("sack_rate_edge",),
    "turnover_penalty_rates": ("turnover_rate_edge", "penalty_rate_edge"),
    "cpoe_air_yards": ("cpoe_edge", "air_yards_edge"),
    "qb_expected_value": ("qb_exp_value_diff",),
    "qb_uncertainty": ("qb_p_prior_home", "qb_p_prior_away", "qb_sd_home", "qb_sd_away", "qb_unc_x_elo"),
    "injury_burden": ("inj_burden_home", "inj_burden_away"),
    "context_additions": ("home_bye", "away_bye", "home_short_week", "away_short_week", "primetime", "week_index",
                          "home_games_before", "away_games_before"),
}


def logreg_factory():
    """v0's logistic regression (median imputation from the training rows, standardise, C=0.05) plus a missingness indicator for
    every feature that has missing values in the TRAINING rows, so absent information is modelled, not silently averaged."""
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=0.05, max_iter=2000))


def margin_factory():
    return GaussianLinear(10.0)


@dataclass(frozen=True)
class LadderSpec:
    name: str
    groups: tuple[str, ...]                  # registered feature-group names added to B0
    features: tuple[str, ...]
    diagnostic_only: bool = False
    description: str = ""

    def __post_init__(self):
        if market_features(self.features):
            raise MarketLeakError(f"{self.name} uses market features {market_features(self.features)}: the independent model never does")
        if oracle_features(self.features) and not self.diagnostic_only:
            raise OracleLeakError(f"{self.name} uses oracle features {oracle_features(self.features)} but is not diagnostic_only")
        if len(set(self.features)) != len(self.features):
            raise ValueError(f"{self.name}: duplicate features")

    def classifier(self) -> ModelSpec:
        # Phase 0's ModelSpec has no diagnostic flag, so a diagnostic spec is renamed: it cannot be mistaken for a candidate in any record.
        name = f"DIAGNOSTIC-oracle:{self.name}" if self.diagnostic_only else self.name
        return ModelSpec(name=name, version=LADDER_VERSION, features=self.features, factory=logreg_factory, description=self.description)

    def regression(self) -> RegressionSpec:
        return RegressionSpec(name=self.name, version=LADDER_VERSION, features=self.features, factory=margin_factory, target="margin",
                              description=self.description, diagnostic_only=self.diagnostic_only)

    def spec_hash(self) -> str:
        return stable_hash({"name": self.name, "groups": list(self.groups), "features": list(self.features),
                            "diagnostic_only": self.diagnostic_only, "version": LADDER_VERSION}, 16)


def b0() -> LadderSpec:
    return LadderSpec("B0", (), B0_FEATURES, description="v0 schedule context + Elo difference; no quarterback term")


def with_groups(*groups: str, diagnostic_only: bool = False, extra: tuple[str, ...] = ()) -> LadderSpec:
    missing = [g for g in groups if g not in GROUP_FEATURES]
    if missing:
        raise KeyError(f"no model columns declared for group(s) {missing}; known: {sorted(GROUP_FEATURES)}")
    feats = B0_FEATURES + tuple(c for g in groups for c in GROUP_FEATURES[g]) + tuple(extra)
    return LadderSpec("B0+" + "+".join(groups), tuple(groups), feats, diagnostic_only,
                      f"B0 plus {', '.join(groups)}")


def family_specs(family: tuple[str, ...]) -> dict[str, LadderSpec]:
    """One spec per declared screening id (e.g. 'F3_early_down'), each B0 plus that single group."""
    out = {}
    for fid in family:
        g = fid.split("_", 1)[1]
        s = with_groups(g)
        out[fid] = LadderSpec(f"B0+{fid}", s.groups, s.features, False, s.description)
    return out


# ------------------------------------------------------------------ margin -> win probability
def _phi(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf, otypes=[float])(np.asarray(x, dtype=float) / math.sqrt(2.0)))


def margin_to_win_prob(mu, sigma) -> np.ndarray:
    """P(home wins) from a Gaussian forecast of the integer margin: P(margin >= 1) + 0.5 P(margin = 0), continuity-corrected.

    The Gaussian shape is an approximation (real margins clump at 3 and 7), so a wrapped probability is judged by the same
    calibration slope/intercept as any other probability and never assumed to be calibrated."""
    mu, sigma = np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float)
    if (sigma <= 0).any() or not np.isfinite(sigma).all():
        raise ValueError("sigma must be positive and finite")
    win = _phi((mu - 0.5) / sigma)
    tie = _phi((0.5 - mu) / sigma) - _phi((-0.5 - mu) / sigma)
    return win + 0.5 * tie
