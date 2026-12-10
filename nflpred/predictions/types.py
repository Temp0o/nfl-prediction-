"""Immutable prediction types (contract only: there is no store, no service and no application behind them in Phase 2).

Two kinds of forecast exist and they are different TYPES with different id prefixes:

  OfficialPrediction  id `off-...`  what the system would publish for a game at a cutoff. Built only from information known strictly
                                    before that cutoff; the as-of rule is checked when the object is constructed and a violation raises.
  ScenarioPrediction  id `scn-...`  a what-if: an official prediction plus explicit, listed assumptions. It is never a forecast, carries
                                    `is_official = False`, and can only be created by `predictions.scenario`, which has no handle to
                                    any official record.

Ids are content hashes of the canonical JSON of every other field, so an object cannot be altered without its id disagreeing
(`verify()`), and equal content always gets an equal id. Missing information is represented by `None` plus a `degraded` reason; it is
never replaced by zero, and NaN/inf are refused.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from typing import Any

from ..data.asof import LeakageError

OFFICIAL_PREFIX = "off-"
SCENARIO_PREFIX = "scn-"
CUTOFFS = ("early", "final")
EVIDENCE_TIERS = ("not_demonstrated", "dev_significant", "validation_consistent", "live_accumulating")


class ContractError(ValueError):
    """A prediction or observation violates its schema."""


# ------------------------------------------------------------------ helpers
def utc(ts: datetime | str) -> datetime:
    """A timezone-aware UTC datetime. Naive input is refused: it hides leakage bugs."""
    d = datetime.fromisoformat(ts) if isinstance(ts, str) else ts
    if d.tzinfo is None:
        raise ContractError(f"timestamp {ts!r} has no timezone")
    return d.astimezone(timezone.utc)


def iso(d: datetime) -> str:
    return utc(d).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _finite(x: float | None, name: str) -> None:
    if x is not None and not math.isfinite(x):
        raise ContractError(f"{name} must be finite or None, got {x!r}")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def content_id(prefix: str, payload: dict) -> str:
    return prefix + hashlib.sha256(canonical_json(payload).encode()).hexdigest()[:20]


# ------------------------------------------------------------------ pieces
@dataclass(frozen=True)
class FactorContribution:
    """One named contribution to the home log-odds (or margin) relative to a stated reference. Exact for additive models."""
    name: str
    value: float
    unit: str = "logit"
    note: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ContractError("a factor needs a name")
        if self.unit not in ("logit", "points"):
            raise ContractError(f"unknown factor unit {self.unit!r}")
        if self.value is None or not math.isfinite(self.value):
            raise ContractError(f"factor {self.name!r} has no finite value (a missing factor is omitted and listed in `degraded`, never zero-filled)")


@dataclass(frozen=True)
class Assumption:
    """What a scenario changes: which input, from what, to what, and why."""
    key: str
    from_value: float | None
    to_value: float
    note: str = ""

    def __post_init__(self) -> None:
        if not self.key:
            raise ContractError("an assumption needs a key")
        _finite(self.from_value, "from_value")
        _finite(self.to_value, "to_value")


# ------------------------------------------------------------------ the official forecast
@dataclass(frozen=True)
class OfficialPrediction:
    prediction_id: str
    game_id: str
    cutoff: str                       # "early" | "final"
    cutoff_utc: datetime
    kickoff_utc: datetime
    max_input_known_at: datetime      # the latest `known_at` of ANY input that reached the model: must be strictly before cutoff_utc
    model_name: str
    model_version: str
    feature_hash: str                 # hash of the feature row the model saw
    code_commit: str
    p_home_win: float
    margin_mean: float | None = None
    margin_sd: float | None = None
    factors: tuple[FactorContribution, ...] = ()
    degraded: tuple[str, ...] = ()    # inputs that were unavailable/missing and how that was handled (never silent)
    evidence_tier: str = "not_demonstrated"
    is_official: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        for name in ("cutoff_utc", "kickoff_utc", "max_input_known_at"):
            object.__setattr__(self, name, utc(getattr(self, name)))
        if not self.prediction_id.startswith(OFFICIAL_PREFIX):
            raise ContractError(f"an official prediction id must start with {OFFICIAL_PREFIX!r}, got {self.prediction_id!r}")
        if self.cutoff not in CUTOFFS:
            raise ContractError(f"cutoff must be one of {CUTOFFS}")
        if self.evidence_tier not in EVIDENCE_TIERS:
            raise ContractError(f"evidence_tier must be one of {EVIDENCE_TIERS}")
        if not (self.p_home_win is not None and math.isfinite(self.p_home_win) and 0.0 < self.p_home_win < 1.0):
            raise ContractError(f"p_home_win must be strictly between 0 and 1, got {self.p_home_win!r}")
        _finite(self.margin_mean, "margin_mean")
        _finite(self.margin_sd, "margin_sd")
        if self.margin_sd is not None and self.margin_sd <= 0:
            raise ContractError("margin_sd must be positive")
        if (self.margin_mean is None) != (self.margin_sd is None):
            raise ContractError("margin_mean and margin_sd come together or not at all")
        assert_prediction_asof(self.cutoff_utc, self.kickoff_utc, self.max_input_known_at)
        object.__setattr__(self, "factors", tuple(self.factors))
        object.__setattr__(self, "degraded", tuple(self.degraded))

    def _payload(self) -> dict:
        d = to_jsonable(self)
        d.pop("prediction_id")
        return d

    def expected_id(self) -> str:
        return content_id(OFFICIAL_PREFIX, self._payload())

    def verify(self) -> bool:
        return self.prediction_id == self.expected_id()

    @classmethod
    def create(cls, **kw) -> "OfficialPrediction":
        """Build with the content-derived id (the only way to get an id that verifies)."""
        draft = cls(prediction_id=OFFICIAL_PREFIX + "0" * 20, **kw)
        return replace(draft, prediction_id=draft.expected_id())

    def to_dict(self) -> dict:
        return to_jsonable(self)

    @classmethod
    def from_dict(cls, d: dict) -> "OfficialPrediction":
        d = dict(d)
        if d.pop("is_official", True) is not True:
            raise ContractError("not an official prediction")
        d["factors"] = tuple(FactorContribution(**f) for f in d.get("factors", ()))
        d["degraded"] = tuple(d.get("degraded", ()))
        out = cls(**d)
        if not out.verify():
            raise ContractError("prediction_id does not match the content: the record was altered")
        return out


# ------------------------------------------------------------------ the what-if
@dataclass(frozen=True)
class ScenarioPrediction:
    """A what-if built on a referenced official prediction. NOT a forecast: it can never be mistaken for one by type, id or flag."""
    scenario_id: str
    base_prediction_id: str           # a reference by id only; the scenario holds no handle to the official record
    game_id: str
    cutoff: str
    assumptions: tuple[Assumption, ...]
    p_home_win: float
    base_p_home_win: float
    factors: tuple[FactorContribution, ...] = ()
    label: str = "SCENARIO - not a forecast"
    is_official: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if not self.scenario_id.startswith(SCENARIO_PREFIX):
            raise ContractError(f"a scenario id must start with {SCENARIO_PREFIX!r}, got {self.scenario_id!r}")
        if not self.base_prediction_id.startswith(OFFICIAL_PREFIX):
            raise ContractError("a scenario must reference an official prediction id")
        if not self.assumptions:
            raise ContractError("a scenario without assumptions is just the official prediction; list what changes")
        for p in (self.p_home_win, self.base_p_home_win):
            if not (p is not None and math.isfinite(p) and 0.0 < p < 1.0):
                raise ContractError(f"probability must be strictly between 0 and 1, got {p!r}")
        if self.cutoff not in CUTOFFS:
            raise ContractError(f"cutoff must be one of {CUTOFFS}")
        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        object.__setattr__(self, "factors", tuple(self.factors))

    def expected_id(self) -> str:
        d = to_jsonable(self)
        d.pop("scenario_id")
        return content_id(SCENARIO_PREFIX, d)

    def verify(self) -> bool:
        return self.scenario_id == self.expected_id()

    @classmethod
    def create(cls, **kw) -> "ScenarioPrediction":
        draft = cls(scenario_id=SCENARIO_PREFIX + "0" * 20, **kw)
        return replace(draft, scenario_id=draft.expected_id())

    def to_dict(self) -> dict:
        return to_jsonable(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ScenarioPrediction":
        d = dict(d)
        if d.pop("is_official", False) is not False:
            raise ContractError("not a scenario")
        d["assumptions"] = tuple(Assumption(**a) for a in d["assumptions"])
        d["factors"] = tuple(FactorContribution(**f) for f in d.get("factors", ()))
        out = cls(**d)
        if not out.verify():
            raise ContractError("scenario_id does not match the content: the record was altered")
        return out


# ------------------------------------------------------------------ guards
def assert_prediction_asof(cutoff_utc: datetime, kickoff_utc: datetime, max_input_known_at: datetime) -> None:
    """Every input must have been known STRICTLY before the cutoff, and the cutoff cannot be after kickoff."""
    if cutoff_utc > kickoff_utc:
        raise LeakageError(f"cutoff {iso(cutoff_utc)} is after kickoff {iso(kickoff_utc)}")
    if max_input_known_at >= cutoff_utc:
        raise LeakageError(f"an input known at {iso(max_input_known_at)} reached a prediction with cutoff {iso(cutoff_utc)}; "
                           "inputs must be known strictly before the cutoff")


def require_official(x: object) -> OfficialPrediction:
    if not isinstance(x, OfficialPrediction):
        raise TypeError(f"expected an OfficialPrediction, got {type(x).__name__} (a scenario is never accepted where an official prediction is required)")
    if not x.verify():
        raise ContractError("official prediction failed its content-hash check")
    return x


def to_jsonable(obj: Any) -> Any:
    """Plain, JSON-serialisable structure (datetimes -> ISO UTC strings, tuples -> lists). NaN/inf cannot be represented."""
    if isinstance(obj, datetime):
        return iso(obj)
    if hasattr(obj, "__dataclass_fields__"):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (tuple, list)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ContractError(f"non-finite number {obj!r} cannot be serialised")
    return obj


# ------------------------------------------------------------------ exact additive factors
def additive_contributions(names: tuple[str, ...], coef, x, reference, *, unit: str = "logit") -> tuple[FactorContribution, ...]:
    """For a model that is additive on the logit (or margin) scale: contribution_i = coef_i * (x_i - reference_i). They sum EXACTLY to
    the difference between the model output at x and at the reference. A missing x_i is refused (list it as degraded instead)."""
    if not (len(names) == len(coef) == len(x) == len(reference)):
        raise ContractError("names, coef, x and reference must have the same length")
    out = []
    for n, c, xi, ri in zip(names, coef, x, reference):
        if xi is None or ri is None or not (math.isfinite(xi) and math.isfinite(ri) and math.isfinite(c)):
            raise ContractError(f"factor {n!r} has a missing or non-finite input; it cannot be decomposed")
        out.append(FactorContribution(n, float(c) * (float(xi) - float(ri)), unit))
    return tuple(out)
