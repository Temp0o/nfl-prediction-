"""Fit the frozen B0 pair once, and freeze it as a `ModelArtifact` (docs/PHASE3_PLAN.md section 6).

B0 itself is unchanged: this module only calls Phase 2's `logreg_factory()` and `margin_factory()` on the training rows and copies the
fitted parameters into an explicit artifact. Training rows are every played game of the seasons `first_season .. target_season - 1`
(the classifier excludes ties, the margin model keeps them), and a row is refused unless its result was available strictly before
`as_of_fit`. Nothing here scores anything.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from ..predictions.artifact import ModelArtifact, assert_training_rows
from . import game_model as G

MODEL_VERSION = "p3.live_b0.1"


def _classifier_params(pipe) -> tuple[dict, tuple[str, ...]]:
    imp, sc, lr = pipe.steps[0][1], pipe.steps[1][1], pipe.steps[2][1]
    n = len(imp.statistics_)
    if np.isnan(imp.statistics_).any():
        raise ValueError("a feature was entirely missing in the training rows")
    ind = [int(i) for i in (imp.indicator_.features_ if imp.indicator_ is not None else [])]
    params = {"imputer_statistics": [float(v) for v in imp.statistics_], "indicator_features": ind,
              "scaler_mean": [float(v) for v in sc.mean_], "scaler_scale": [float(v) for v in sc.scale_],
              "coef": [float(v) for v in lr.coef_.ravel()], "intercept": float(lr.intercept_[0])}
    if len(params["coef"]) != n + len(ind):
        raise ValueError("classifier coefficient count does not match the transformed feature count")
    return params, tuple(ind)


def _margin_params(model) -> dict:
    return {"imputer_statistics": [float(v) for v in model._imp.statistics_], "scaler_mean": [float(v) for v in model._sc.mean_],
            "scaler_scale": [float(v) for v in model._sc.scale_], "coef": [float(v) for v in model._m.coef_.ravel()],
            "intercept": float(model._m.intercept_), "sigma": float(model._sigma)}


def fit_artifact(spec: G.LadderSpec, frame: pd.DataFrame, known_at: pd.Series, *, target_season: int, as_of_fit: datetime, data_snapshot_id: str,
                 frame_hash: str, code_commit: str, config_hash: str, created_at: datetime, model_version: str, name: str,
                 first_season: int = 1999) -> ModelArtifact:
    """Fit one frozen Phase 2 ladder specification once and freeze it. `frame`: labelled feature frame (`season`, `game_id`, the spec's
    features, `margin`, `home_win`, `tie`). `known_at`: when each game's result became available, indexed by game_id."""
    feats = list(spec.features)
    d = frame[(frame["season"] >= first_season) & (frame["season"] < target_season)]
    d = d[d["margin"].notna()]
    if d.empty:
        raise ValueError("no training rows")
    ka = known_at.reindex(d["game_id"].to_numpy())
    if ka.isna().any():
        raise ValueError("a training game has no result_available_at")
    last = assert_training_rows(d["season"].to_numpy(), list(pd.to_datetime(ka.to_numpy(), utc=True)), target_season=target_season, as_of=as_of_fit)
    cls_rows = d[d["tie"] == 0]
    clf = spec.classifier().build().fit(cls_rows[feats], cls_rows["home_win"])
    cparams, ind = _classifier_params(clf)
    reg = spec.regression().factory().fit(d[feats], d["margin"])
    train = {"first_season": int(first_season), "last_season": int(target_season) - 1,
             "seasons": sorted(int(s) for s in d["season"].unique()), "n_classifier": int(len(cls_rows)), "n_margin": int(len(d)),
             "max_known_at": last.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "as_of_fit": pd.Timestamp(as_of_fit).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
             "target_season": int(target_season), "data_snapshot_id": data_snapshot_id, "frame_hash": frame_hash}
    return ModelArtifact.create(model_name=name, model_version=model_version, features=tuple(feats), classifier=cparams,
                                margin=_margin_params(reg), modelled_missing=tuple(feats[i] for i in ind), train=train,
                                created_at=created_at, code_commit=code_commit, config_hash=config_hash)


def fit_b0_artifact(frame: pd.DataFrame, known_at: pd.Series, *, target_season: int, as_of_fit: datetime, data_snapshot_id: str,
                    frame_hash: str, code_commit: str, config_hash: str, created_at: datetime, first_season: int = 1999,
                    name: str = "B0") -> ModelArtifact:
    return fit_artifact(G.b0(), frame, known_at, target_season=target_season, as_of_fit=as_of_fit, data_snapshot_id=data_snapshot_id,
                        frame_hash=frame_hash, code_commit=code_commit, config_hash=config_hash, created_at=created_at,
                        model_version=MODEL_VERSION, name=name, first_season=first_season)
