"""Pure prediction builder: an input extract + a fitted artifact + issue metadata -> a labelled prediction (or a recorded refusal).

The input extract is a plain JSON-able dict that holds every input the model saw, where each came from and when it became known
(docs/PHASE3_PLAN.md section 9.1). It is embedded in every ledger entry, so an entry can be audited without the git-ignored data store:
`predict_from_extract` recomputes the probability, margin and feature hash from the extract and the artifact alone, bit-for-bit.

Nothing here reads a file, a clock or a network. The caller supplies `issued_at`; the as-of rules are enforced by `status.decide_status`
and by the `OfficialPrediction` constructor, so a prediction that breaks them cannot be built.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import Mapping

from ..data.asof import LeakageError
from .artifact import ArtifactError, ModelArtifact, RawPrediction
from .guard import EstimatedAvailabilityError, InputGuard, MissingInputError
from .status import OFFICIAL_BASES, StatusInputs, decide_status, plausible_kickoff
from .types import ContractError, OfficialPrediction, canonical_json, iso, utc

EXTRACT_VERSION = 2                     # version 2 adds the `availability` block (decision D12); version 1 entries stay readable and are never official
SUPPORTED_EXTRACT_VERSIONS = (1, 2)
REQUIRED_KEYS = ("version", "game_id", "home_team", "away_team", "kickoff_utc", "as_of", "features", "elo", "indoor", "history", "schedule",
                 "schedule_hash", "schedule_witnessed", "schedule_witness_reason", "games_ahead", "bases_allowed", "n_estimated_inputs",
                 "n_history_after_cutoff", "max_input_known_at")


@dataclass(frozen=True)
class IssueContext:
    issued_at: datetime
    data_snapshot_id: str
    snapshot_created_at: datetime
    data_horizon: datetime
    witness_snapshot_id: str | None
    final_minutes_before_kickoff: int
    code_commit: str
    role: str = "primary"
    evidence_tier: str = "baseline"
    horizon_verified: bool = True        # False for a legacy snapshot whose horizon is only the latest fetch time: such a snapshot is never official


@dataclass(frozen=True)
class Outcome:
    game_id: str
    status: str                            # "official" | "provisional" | "withheld"
    reasons: tuple[str, ...]               # why it is not official, or why it was withheld
    prediction: OfficialPrediction | None


def feature_hash(artifact: ModelArtifact, features: Mapping[str, float | None]) -> str:
    rows = [[f, None if features[f] is None else float(features[f])] for f in artifact.features]
    return hashlib.sha256(canonical_json(rows).encode()).hexdigest()[:16]


def validate_extract(extract: Mapping) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in extract]
    if missing:
        raise ContractError(f"input extract is missing {missing}")
    if extract["version"] not in SUPPORTED_EXTRACT_VERSIONS:
        raise ContractError(f"unknown extract version {extract['version']!r}")
    if extract["version"] >= 2 and "availability" not in extract:
        raise ContractError("a version 2 input extract must carry its `availability` block")


def provenance_summary(extract: Mapping) -> dict:
    """The small, human-readable account of where the inputs came from, stored next to every prediction."""
    bases: dict[str, int] = {}
    for side in ("home", "away"):
        b = extract["elo"][side]["basis"]
        bases[b] = bases.get(b, 0) + 1
    return {"elo_bases": bases, "estimated_input_records": int(extract["n_estimated_inputs"]),
            "excluded_post_as_of_records_present_in_snapshot": int(extract["n_history_after_cutoff"]),
            "elo_stale": {s: int(extract["elo"][s]["stale"]) for s in ("home", "away")},
            "indoor_prior_records": int(extract["indoor"]["n_avail"]), "history_games": int(extract["history"]["n_games"]),
            "max_input_known_at": extract["max_input_known_at"], "schedule_witnessed": bool(extract["schedule_witnessed"]),
            "schedule_witness_reason": extract["schedule_witness_reason"], "bases_allowed": bool(extract["bases_allowed"])}


def predict_from_extract(artifact: ModelArtifact, extract: Mapping) -> tuple[RawPrediction, str]:
    """Recompute the model output and the feature hash from the extract alone."""
    validate_extract(extract)
    return artifact.predict(extract["features"]), feature_hash(artifact, extract["features"])


def _degraded(extract: Mapping, guard_notes: tuple[str, ...]) -> tuple[str, ...]:
    out = list(guard_notes)
    if extract["n_estimated_inputs"]:
        out.append(f"{extract['n_estimated_inputs']} input record(s) rely on a fallback (estimated) availability time")
    for side in ("home", "away"):
        if extract["elo"][side]["stale"]:
            out.append(f"{side} team's previous result was not yet available at as_of (36-hour rule); its rating is from an earlier game")
    return tuple(out)


def estimated_bound_problem(extract: Mapping, as_of: datetime) -> str | None:
    """Decision D12. Why the records that rest on an ESTIMATED availability time cannot be relied on at `as_of`, or None when they can.

    Each such record must have a conservative upper bound on its availability (latest possible kickoff + a loose cap on the game length + the 36-hour lag,
    computed in features/provenance.py and stored in the extract) that is STRICTLY before `as_of`. The estimated point time is not enough. Nothing is taken on
    trust from the summary counts: the stored latest bound is re-compared here and the counts must agree with each other. A version 1 extract (written before
    this rule existed) carries no bound; it is accepted for provisional entries already in the ledgers and can never support an official entry
    (`legacy_extract` below), so it is not judged here."""
    if extract["version"] < 2:
        return None
    est = extract["availability"]["estimated"]
    n = int(est["n"])
    if n != int(extract["n_estimated_inputs"]) or n != sum(len(v) for v in est["records"].values()):
        return "the estimated-record counts in the extract disagree with each other"
    if n == 0:
        return None
    if est["max_upper_bound"] is None:
        return "an estimated record has no computable upper bound on its availability time"
    if int(est["n_unbounded"]) != 0 or not utc(est["max_upper_bound"]) < as_of:
        return (f"the latest conservative upper bound on the estimated records' availability, {est['max_upper_bound']}, is not strictly before as_of "
                f"{iso(as_of)} (record {est.get('binding_game_id')})")
    return None


def legacy_extract(extract: Mapping) -> bool:
    """A version 1 extract has no availability bounds: its estimated records cannot be shown to be bounded, so the ledger never writes it as official."""
    return extract["version"] < 2


def check_inputs(artifact: ModelArtifact, extract: Mapping, as_of: datetime) -> tuple[tuple[str, ...], str | None]:
    """The input guard for one extract: (degraded notes, why it is withheld or None). Shared by `build_prediction` and the read-only preview, so
    a preview can never show a game that the ledger path would refuse to predict."""
    guard = InputGuard(artifact.features, artifact.modelled_missing)
    try:
        notes = guard.check(extract["features"])
        guard.check_teams(extract["elo"]["home"]["src_game_id"], extract["elo"]["away"]["src_game_id"])
        if not extract["max_input_known_at"]:
            raise MissingInputError("no input record with a known availability time reached the model")
        problem = estimated_bound_problem(extract, as_of)
        if problem is not None:
            raise EstimatedAvailabilityError(problem)
    except MissingInputError as e:
        return (), f"{type(e).__name__}: {e}"
    return notes, None


def records_defensible(extract: Mapping, as_of: datetime) -> bool:
    """Re-check, from the record-level facts stored IN the extract, that every input record has a defensible availability time: an allowed basis (never
    `initial_load_backfill`, `none` or anything unrecognised), a `known_at` that exists and is strictly before `as_of`, no roof-history record or rating
    input with a disallowed basis. The summary flag `bases_allowed` is not taken on trust: a forged or stale flag cannot make a record official."""
    for side in ("home", "away"):
        e = extract["elo"][side]
        if e["basis"] not in OFFICIAL_BASES or not e["known_at"] or not utc(e["known_at"]) < as_of:
            return False
    if extract["indoor"].get("n_disallowed_basis", 0):
        return False
    ratings = extract.get("ratings")
    if ratings is not None and not ratings["provenance"]["bases_allowed"]:
        return False
    return True


def build_prediction(artifact: ModelArtifact, extract: Mapping, issue: IssueContext) -> Outcome:
    """Raises LeakageError for an impossible combination (nothing may be recorded); otherwise returns an official, a provisional or a withheld outcome."""
    validate_extract(extract)
    if not artifact.verify():
        raise ArtifactError("model artifact failed its content-hash check")
    gid = extract["game_id"]
    as_of, kickoff = utc(extract["as_of"]), utc(extract["kickoff_utc"])
    games_ahead = extract["games_ahead"]
    guard_notes, withheld = check_inputs(artifact, extract, as_of)
    guard_ok = withheld is None
    known = utc(extract["max_input_known_at"]) if extract["max_input_known_at"] else None
    provenance_ok = bool(extract["bases_allowed"]) and known is not None and known < as_of and records_defensible(extract, as_of)
    decision = decide_status(StatusInputs(
        issued_at=issue.issued_at, as_of=as_of, snapshot_created_at=issue.snapshot_created_at, data_horizon=issue.data_horizon,
        kickoff_utc=kickoff, final_minutes_before_kickoff=issue.final_minutes_before_kickoff, games_ahead_home=int(games_ahead["home"]),
        games_ahead_away=int(games_ahead["away"]), schedule_witnessed=bool(extract["schedule_witnessed"]), provenance_ok=provenance_ok,
        guard_ok=guard_ok, artifact_created_at=artifact.created_at, artifact_max_train_known_at=artifact.max_train_known_at,
        horizon_verified=issue.horizon_verified, kickoff_plausible=plausible_kickoff(kickoff, extract["schedule"].get("stadium_id")),
        model_serves_season=int(extract["schedule"].get("season", str(extract["game_id"])[:4])) == int(artifact.train["target_season"])))
    if withheld is not None:
        return Outcome(gid, "withheld", (withheld,), None)
    if known is not None and known >= as_of:
        raise LeakageError(f"{gid}: an input known at {iso(known)} reached a prediction with as_of {iso(as_of)}")
    raw, fh = predict_from_extract(artifact, extract)
    wit = issue.witness_snapshot_id if extract["schedule_witnessed"] else None
    pred = OfficialPrediction.create(
        game_id=gid, cutoff="final" if decision.status == "official" else "asof", cutoff_utc=as_of, kickoff_utc=kickoff, max_input_known_at=known,
        model_name=artifact.model_name, model_version=artifact.model_version, feature_hash=fh, code_commit=issue.code_commit,
        p_home_win=raw.p_home_win, margin_mean=raw.margin_mean, margin_sd=raw.margin_sd, factors=raw.factors,
        degraded=_degraded(extract, guard_notes), evidence_tier=issue.evidence_tier, schema_version=2, status=decision.status,
        role=issue.role, issued_at=issue.issued_at, as_of=as_of, data_snapshot_id=issue.data_snapshot_id,
        snapshot_created_at=issue.snapshot_created_at, data_horizon=issue.data_horizon, witness_snapshot_id=wit, model_id=artifact.model_id,
        games_ahead_home=int(games_ahead["home"]), games_ahead_away=int(games_ahead["away"]),
        projection=bool(games_ahead["home"] or games_ahead["away"]))
    return Outcome(gid, decision.status, decision.reasons, pred)
