"""The promotion rule: a change ships only if it provably helps, not because accuracy bounced up.

Both conditions must hold on pooled development + validation games:
  1. The paired cluster-bootstrap CI of (candidate - reference) log loss lies entirely below zero.
  2. The candidate beats the reference in at least `min_season_consistency` of seasons.
Accuracy alone is never grounds for promotion.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import EvalCfg, PromotionCfg
from .bootstrap import mean_ci


@dataclass
class PromotionDecision:
    promote: bool
    mean_diff: float
    ci_low: float
    ci_high: float
    n_games: int
    n_seasons: int
    season_consistency: float
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: (bool(v) if k == "promote" else v) for k, v in self.__dict__.items()}


def decide(diff, groups, seasons, promo: PromotionCfg, ev: EvalCfg) -> PromotionDecision:
    """`diff` = per-game (candidate loss - reference loss); negative means the candidate is better."""
    diff = np.asarray(diff, dtype=float)
    seasons = np.asarray(seasons)
    ci = mean_ci(diff, groups, n_boot=ev.bootstrap_n, level=promo.ci_level, seed=ev.seed)
    uniq = np.unique(seasons)
    wins = sum(diff[seasons == s].mean() < 0 for s in uniq)
    consistency = wins / len(uniq)
    reasons = []
    level = int(promo.ci_level * 100)
    if ci["ci_low"] > 0:
        reasons.append(f"candidate is significantly WORSE: {level}% CI [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}] is above zero")
    elif not ci["ci_high"] < 0:
        reasons.append(f"{level}% CI [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}] does not exclude zero")
    if consistency < promo.min_season_consistency:
        reasons.append(f"wins {wins}/{len(uniq)} seasons ({consistency:.0%}) < required {promo.min_season_consistency:.0%}")
    return PromotionDecision(promote=not reasons, mean_diff=ci["value"], ci_low=ci["ci_low"], ci_high=ci["ci_high"],
                             n_games=len(diff), n_seasons=len(uniq), season_consistency=float(consistency),
                             reasons=reasons or ["clears both conditions"])
