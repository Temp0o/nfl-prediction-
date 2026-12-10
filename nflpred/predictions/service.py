"""The service contract (signatures only; Phase 2 ships no implementation, store or application behind it).

Anything that will later call the engine - a dashboard, an API, a local assistant - may use exactly these functions and nothing else:

  * `predict_official` returns an `OfficialPrediction` built from information known strictly before the cutoff;
  * `explain` returns the exact additive factors of an official prediction;
  * `what_if` returns a `ScenarioPrediction` and never touches an official record;
  * `submit_observation` accepts a user-provided `Observation` (marked `unverified` / `llm_extracted` where it came from a model);
    it can change which inputs are available to FUTURE predictions at their own cutoffs and can never alter or create a forecast.

A local language model may call `submit_observation`, `explain` and `what_if`; it never produces probabilities and never retrains.
"""
from __future__ import annotations

from datetime import datetime
from typing import Mapping, Protocol

from ..observations.schema import Observation
from .types import FactorContribution, OfficialPrediction, ScenarioPrediction


class PredictionService(Protocol):
    def predict_official(self, game_id: str, cutoff: str) -> OfficialPrediction: ...

    def explain(self, prediction_id: str) -> tuple[FactorContribution, ...]: ...

    def what_if(self, prediction_id: str, changes: Mapping[str, float]) -> ScenarioPrediction: ...

    def submit_observation(self, observation: Observation, now: datetime) -> str: ...
