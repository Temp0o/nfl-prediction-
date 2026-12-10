"""Fit the frozen shadow model B0 + F1 (score-margin ridge rating edge) once and freeze it as a `ModelArtifact`.

Identical machinery to `live_b0` (the same classifier and margin factories, the same training-row rules); only the specification differs:
B0's six features plus `score_margin_edge`. The rating's constants are the frozen Phase 2 values (`config/phase2.toml [ratings.frozen]`):
nothing is tuned here. Nothing in this module scores a game, and it is never imported by the B0 serving path.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from ..predictions.artifact import ModelArtifact
from . import game_model as G
from .live_b0 import fit_artifact

MODEL_VERSION = "p3.live_f1.1"
FAMILY_ID = "F1_score_ridge"
F1_GROUPS = ["elo", "context", "score_ridge"]


def f1_spec() -> G.LadderSpec:
    return G.family_specs((FAMILY_ID,))[FAMILY_ID]


def fit_f1_artifact(frame: pd.DataFrame, known_at: pd.Series, *, target_season: int, as_of_fit: datetime, data_snapshot_id: str,
                    frame_hash: str, code_commit: str, config_hash: str, created_at: datetime, first_season: int = 1999) -> ModelArtifact:
    spec = f1_spec()
    return fit_artifact(spec, frame, known_at, target_season=target_season, as_of_fit=as_of_fit, data_snapshot_id=data_snapshot_id,
                        frame_hash=frame_hash, code_commit=code_commit, config_hash=config_hash, created_at=created_at,
                        model_version=MODEL_VERSION, name=spec.name, first_season=first_season)
