"""A fitted model as plain data: explicit coefficients, a content-hash id, and a forward pass that needs no scikit-learn.

Why explicit parameters rather than a pickle: the artifact can be read by a person, hashed, diffed, stored in git, and re-evaluated
bit-for-bit later. `model_id` is the hash of EVERYTHING in the artifact (parameters, training metadata, creation time, code commit), so a
changed byte changes the id; `params_hash` covers only the parameters and the training window, so two fits of the same data compare equal.

The classifier mirrors  SimpleImputer(median, add_indicator) -> StandardScaler -> LogisticRegression  and the margin model mirrors
SimpleImputer(median) -> StandardScaler -> Ridge with a constant residual sigma, i.e. exactly Phase 2's B0 pair. Parity with the fitted
scikit-learn objects is a test.

Training window rule (docs/PHASE3_PLAN.md section 6): a model used for season Y is trained on seasons < Y only, and every training row's
result must have become available strictly before the prediction's `as_of`. `assert_training_rows` enforces both when an artifact is fitted,
and `assert_scorable` refuses to score an artifact on a season it was trained on.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Mapping, Sequence

import numpy as np

from ..data.asof import LeakageError
from .types import ContractError, FactorContribution, canonical_json, iso, utc

ARTIFACT_SCHEMA = 1
MODEL_PREFIX = "mdl-"


class ArtifactError(ValueError):
    """The artifact is malformed, altered, or used outside its training window."""


def _f(x) -> float:
    return float(x)


def _vec(a) -> list[float]:
    return [float(v) for v in np.asarray(a, dtype=float).ravel()]


def assert_training_rows(seasons: Sequence[int], known_at: Sequence[datetime], *, target_season: int, as_of: datetime) -> datetime:
    """Every training row is from a season before `target_season` and its result was known strictly before `as_of`.
    Returns the latest known_at (stored on the artifact)."""
    s = np.asarray(list(seasons), dtype="int64")
    if len(s) == 0:
        raise ArtifactError("no training rows")
    if (s >= target_season).any():
        raise LeakageError(f"training rows from season(s) {sorted(set(int(v) for v in s[s >= target_season]))} "
                           f"are not before the target season {target_season}")
    ks = [utc(k) for k in known_at]
    if len(ks) != len(s):
        raise ArtifactError("seasons and known_at must have the same length")
    last, cut = max(ks), utc(as_of)
    if last >= cut:
        raise LeakageError(f"a training row's result was known at {iso(last)}, not strictly before as_of {iso(cut)}")
    return last


def _expit(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1.0 + e)
    return out


@dataclass(frozen=True)
class RawPrediction:
    p_home_win: float
    margin_mean: float
    margin_sd: float
    logit: float
    factors: tuple[FactorContribution, ...]
    degraded: tuple[str, ...]


@dataclass(frozen=True)
class ModelArtifact:
    model_id: str
    model_name: str
    model_version: str
    features: tuple[str, ...]
    classifier: Mapping                  # imputer_statistics, indicator_features, scaler_mean, scaler_scale, coef, intercept
    margin: Mapping                      # imputer_statistics, scaler_mean, scaler_scale, coef, intercept, sigma
    modelled_missing: tuple[str, ...]    # features that had missing values in the classifier's training rows
    train: Mapping                       # first_season, last_season, seasons, n_classifier, n_margin, max_known_at, as_of_fit, data_snapshot_id, frame_hash
    created_at: datetime
    code_commit: str
    config_hash: str
    schema: int = ARTIFACT_SCHEMA

    # ---------------------------------------------------------------- identity
    def _body(self) -> dict:
        return {"schema": self.schema, "model_name": self.model_name, "model_version": self.model_version, "features": list(self.features),
                "classifier": _plain(self.classifier), "margin": _plain(self.margin), "modelled_missing": list(self.modelled_missing),
                "train": _plain(self.train), "created_at": iso(self.created_at), "code_commit": self.code_commit, "config_hash": self.config_hash}

    def expected_id(self) -> str:
        return MODEL_PREFIX + hashlib.sha256(canonical_json(self._body()).encode()).hexdigest()[:20]

    def verify(self) -> bool:
        return self.model_id == self.expected_id()

    def params_hash(self) -> str:
        b = self._body()
        keep = {"features": b["features"], "classifier": b["classifier"], "margin": b["margin"], "modelled_missing": b["modelled_missing"],
                "train_seasons": b["train"].get("seasons"), "train_n": [b["train"].get("n_classifier"), b["train"].get("n_margin")]}
        return hashlib.sha256(canonical_json(keep).encode()).hexdigest()[:16]

    @property
    def train_seasons(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self.train["seasons"])

    @property
    def max_train_known_at(self) -> datetime:
        return utc(self.train["max_known_at"])

    @classmethod
    def create(cls, **kw) -> "ModelArtifact":
        kw["created_at"] = utc(kw["created_at"])
        draft = cls(model_id=MODEL_PREFIX + "0" * 20, **kw)
        return cls(**{**draft.__dict__, "model_id": draft.expected_id()})

    def to_json(self) -> str:
        return json.dumps({"model_id": self.model_id, **self._body()}, indent=1, sort_keys=True, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "ModelArtifact":
        d = json.loads(text)
        try:
            art = cls(model_id=d["model_id"], model_name=d["model_name"], model_version=d["model_version"], features=tuple(d["features"]),
                      classifier=d["classifier"], margin=d["margin"], modelled_missing=tuple(d["modelled_missing"]), train=d["train"],
                      created_at=utc(d["created_at"]), code_commit=d["code_commit"], config_hash=d["config_hash"], schema=int(d["schema"]))
        except KeyError as e:
            raise ArtifactError(f"artifact is missing {e}") from e
        if art.schema != ARTIFACT_SCHEMA:
            raise ArtifactError(f"unknown artifact schema {art.schema}")
        if not art.verify():
            raise ArtifactError("model_id does not match the content: the artifact was altered")
        art._check_shapes()
        return art

    def _check_shapes(self) -> None:
        n, k = len(self.features), len(self.classifier["indicator_features"])
        c, m = self.classifier, self.margin
        ok = (len(c["imputer_statistics"]) == n and len(c["scaler_mean"]) == n + k == len(c["scaler_scale"]) == len(c["coef"])
              and len(m["imputer_statistics"]) == n == len(m["scaler_mean"]) == len(m["scaler_scale"]) == len(m["coef"])
              and all(0 <= i < n for i in c["indicator_features"]) and m["sigma"] > 0)
        if not ok:
            raise ArtifactError("artifact parameter shapes are inconsistent")

    # ---------------------------------------------------------------- use
    def assert_scorable(self, seasons: Sequence[int]) -> None:
        """An artifact can only be scored on seasons it did not train on."""
        overlap = sorted(set(int(s) for s in seasons) & set(self.train_seasons))
        if overlap:
            raise LeakageError(f"model {self.model_id} was trained on season(s) {overlap}; scoring it there would be in-sample")

    def vector(self, values: Mapping[str, float | None]) -> np.ndarray:
        if set(values) != set(self.features):
            raise ArtifactError(f"expected inputs {list(self.features)}, got {sorted(values)}")
        return np.array([np.nan if values[f] is None else float(values[f]) for f in self.features], dtype=float)

    def logit_matrix(self, X: np.ndarray) -> np.ndarray:
        c = self.classifier
        X = np.asarray(X, dtype=float)
        miss = np.isnan(X)
        filled = np.where(miss, np.asarray(c["imputer_statistics"], dtype=float), X)
        ind = miss[:, list(c["indicator_features"])].astype(float)
        v = np.hstack([filled, ind])
        z = (v - np.asarray(c["scaler_mean"], dtype=float)) / np.asarray(c["scaler_scale"], dtype=float)
        return z @ np.asarray(c["coef"], dtype=float) + float(c["intercept"])

    def margin_matrix(self, X: np.ndarray) -> np.ndarray:
        m = self.margin
        X = np.asarray(X, dtype=float)
        filled = np.where(np.isnan(X), np.asarray(m["imputer_statistics"], dtype=float), X)
        z = (filled - np.asarray(m["scaler_mean"], dtype=float)) / np.asarray(m["scaler_scale"], dtype=float)
        return z @ np.asarray(m["coef"], dtype=float) + float(m["intercept"])

    def predict_matrix(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """(p_home_win, margin_mean, margin_sd) for a matrix of feature rows (NaN = missing)."""
        return _expit(self.logit_matrix(X)), self.margin_matrix(X), float(self.margin["sigma"])

    def predict(self, values: Mapping[str, float | None]) -> RawPrediction:
        x = self.vector(values)[None, :]
        c = self.classifier
        logit = float(self.logit_matrix(x)[0])
        p, mu, sd = self.predict_matrix(x)
        if not (math.isfinite(float(p[0])) and math.isfinite(float(mu[0]))):
            raise ArtifactError("non-finite prediction")
        miss = np.isnan(x[0])
        filled = np.where(miss, np.asarray(c["imputer_statistics"], dtype=float), x[0])
        v = np.concatenate([filled, miss[list(c["indicator_features"])].astype(float)])
        names = list(self.features) + [f"missing:{self.features[i]}" for i in c["indicator_features"]]
        eff = np.asarray(c["coef"], dtype=float) / np.asarray(c["scaler_scale"], dtype=float)
        ref = np.asarray(c["scaler_mean"], dtype=float)
        # exact additive decomposition on the logit scale, relative to the training-mean game: logit = intercept + sum(contributions)
        factors = tuple(FactorContribution(n, float(e * (vi - r)), "logit") for n, e, vi, r in zip(names, eff, v, ref))
        degraded = tuple(f"{self.features[i]} unavailable at as_of: handled by the model's missing-value indicator"
                         for i in range(len(self.features)) if miss[i])
        return RawPrediction(float(p[0]), float(mu[0]), float(sd), logit, factors, degraded)


def _plain(obj):
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, datetime):
        return iso(obj)
    return obj
