"""What-if scenarios (contract only).

`run_scenario` is a PURE function: it receives an official prediction and the model's additive coefficients as plain values and returns a
new `ScenarioPrediction`. It has no argument, import or global through which an official record could be read from a store, altered or
created; the official prediction it is given is frozen, and the result is a different type with a different id prefix. The additive
decomposition is exact on the logit scale: each assumption contributes `coef * (to - from)` and the contributions sum to the change in the
home log-odds.
"""
from __future__ import annotations

import math
from typing import Mapping

from .types import Assumption, ContractError, FactorContribution, OfficialPrediction, ScenarioPrediction, require_official


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def run_scenario(base: OfficialPrediction, base_inputs: Mapping[str, float | None], coef: Mapping[str, float],
                 changes: Mapping[str, float], notes: Mapping[str, str] | None = None) -> ScenarioPrediction:
    """base_inputs: the feature values the official model saw (None where missing); coef: the model's logit coefficients per feature;
    changes: feature -> assumed new value. A change to a feature that was missing in the official run, or that the model does not use, is refused."""
    require_official(base)
    if not changes:
        raise ContractError("a scenario needs at least one change")
    notes = notes or {}
    assumptions, factors = [], []
    z0 = _logit(base.p_home_win)
    dz = 0.0
    for key in sorted(changes):
        if key not in coef:
            raise ContractError(f"the model has no coefficient for {key!r}; a scenario cannot change an input the model does not use")
        frm = base_inputs.get(key)
        if frm is None:
            raise ContractError(f"input {key!r} was missing in the official run; a scenario cannot treat missing as a number")
        to = float(changes[key])
        if not math.isfinite(to) or not math.isfinite(float(frm)) or not math.isfinite(float(coef[key])):
            raise ContractError(f"non-finite value for {key!r}")
        contrib = float(coef[key]) * (to - float(frm))
        dz += contrib
        assumptions.append(Assumption(key, float(frm), to, notes.get(key, "")))
        factors.append(FactorContribution(key, contrib, "logit", "scenario change"))
    return ScenarioPrediction.create(game_id=base.game_id, cutoff=base.cutoff, base_prediction_id=base.prediction_id,
                                     assumptions=tuple(assumptions), p_home_win=_sigmoid(z0 + dz), base_p_home_win=base.p_home_win,
                                     factors=tuple(factors))
