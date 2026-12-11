"""Input extracts for the SHADOW model B0 + F1 (docs/PHASE3_PLAN.md sections 8 and 9.1).

F1 adds one number to B0's inputs: the score-margin ridge rating edge. That rating is fitted on every game result that was available strictly
before `as_of` (the last `max_seasons_back` seasons), so the extract has to account for those records too: which games, how known, when. The
account is folded into the two fields the status rule reads (`bases_allowed`, `max_input_known_at`), so a rating built on an unusable record
can never make an official shadow entry, and the full account sits in the extract's `ratings` block for the audit.

This module is only used for the shadow role. The B0 serving path (`extract.py`, `runner.py`, `live_b0.py`) never imports it.
"""
from __future__ import annotations

import pandas as pd

from ..features import pit
from ..features import provenance as prov
from ..features.config import load_phase2_config
from ..phase3_config import EstimatedRule, load_phase3_config
from ..features.ratings import frozen_specs
from ..models.live_f1 import F1_GROUPS
from ..predictions.types import iso
from . import extract as base_extract

RATING_COLUMNS = ("r_home", "r_away", "n_home", "n_away", "hfa", "edge")


def rating_provenance(ctx: pit.BuildContext, max_seasons_back: int, rule: EstimatedRule | None = None) -> dict:
    """Which results the rating was fitted on (those available strictly before as_of, within the seasons the rating looks back over), how
    each became known, and the latest `known_at`. One fit per as-of context: every target shares the same cutoff."""
    t = ctx.targets
    if t.empty:
        raise ValueError("no target games")
    as_of = pd.Timestamp(t["cutoff_utc"].iloc[0])
    s0 = int(t["season"].astype("int64").min())
    h = ctx.history
    used = h[(h["score_available_at"] < as_of) & (h["season"].astype("int64") >= s0 - max_seasons_back)]
    if used.empty:
        raise ValueError("the rating has no results to fit on at as_of")
    basis = prov.basis_of_result(used["result_available_basis"])
    counts = {str(b): int(n) for b, n in basis.value_counts().items()}
    known = pd.to_datetime(used["score_available_at"], utc=True).max()
    if not known < as_of:
        raise prov.LeakageError(f"a rating input is known at {known} which is not before as_of {as_of}")
    ids = sorted(used["game_id"].astype(str))
    rule = rule or load_phase3_config().estimated_rule
    est = used[(basis == prov.RULE_EVENT_LAG_ESTIMATED).to_numpy()]
    ub = prov.estimated_upper_bound(est["kickoff_utc"], est["kickoff_estimated"], est["gameday"], rule)
    finite = ub.dropna()
    return {"n_games": int(len(used)), "bases": counts, "bases_allowed": bool(basis.isin(list(prov.ALLOWED_OFFICIAL)).all()),
            "n_estimated": int(len(est)), "max_known_at": iso(known.to_pydatetime()),
            "games_hash": prov.stable_hash(ids, 16), "first_season_used": int(used["season"].astype("int64").min()),
            # decision D12: the estimated records the rating was fitted on, and whether every one has a conservative upper bound strictly before as_of
            "estimated_ids": sorted(est["game_id"].astype(str)), "n_unbounded": int((ub.isna() | (ub >= as_of)).sum()),
            "max_upper_bound": iso(finite.max().to_pydatetime()) if len(finite) else None,
            "binding_game_id": (str(est.loc[finite.idxmax(), "game_id"]) if len(finite) else None)}


def build_f1_extracts(ctx: pit.BuildContext, features: tuple[str, ...], witness: pd.DataFrame) -> dict[str, dict]:
    """B0's extract fields (Elo, indoor prior, schedule, games ahead ...) with the F1 features, plus the `ratings` account."""
    p2 = load_phase2_config()
    spec = frozen_specs(p2)["score_margin"]
    out = base_extract.build_extracts(ctx, features, witness, groups=F1_GROUPS)
    rf = pit.build_frame(ctx, F1_GROUPS).df.set_index("game_id")
    rp = rating_provenance(ctx, spec.max_seasons_back)
    const = {"family": "score_margin", "half_life_days": spec.half_life_days, "season_carry": spec.season_carry, "lambda": spec.lam,
             "max_seasons_back": spec.max_seasons_back}
    for gid, ex in out.items():
        r = rf.loc[gid]
        ex["ratings"] = {**const, "provenance": rp,
                         **{c: base_extract._num(r[f"score_margin_{c}"]) for c in RATING_COLUMNS}}
        base_known = ex["max_input_known_at"]
        ex["max_input_known_at"] = max([x for x in (base_known, rp["max_known_at"]) if x]) if (base_known or rp["max_known_at"]) else None
        ex["bases_allowed"] = bool(ex["bases_allowed"]) and rp["bases_allowed"]
        ex["n_estimated_inputs"] = int(ex["n_estimated_inputs"]) + rp["n_estimated"]
        est = ex["availability"]["estimated"]
        est["records"]["rating"] = list(rp["estimated_ids"])
        est["n"] = int(est["n"]) + rp["n_estimated"]
        est["n_unbounded"] = int(est["n_unbounded"]) + rp["n_unbounded"]
        if rp["max_upper_bound"] and (est["max_upper_bound"] is None or rp["max_upper_bound"] > est["max_upper_bound"]):
            est["max_upper_bound"], est["binding_game_id"] = rp["max_upper_bound"], rp["binding_game_id"]
        if ex["features"].get("score_margin_edge") != ex["ratings"]["edge"]:
            raise ValueError(f"{gid}: the frame's score_margin_edge and the rating account disagree")
    return out


def fit_live_f1(cfg, p3, run, *, target_season: int, created_at, commit: str):
    """Fit the frozen B0 + F1 once on seasons first_season .. target_season-1 from the snapshot's data. Fitting only: nothing is scored."""
    from ..evaluation import phase2_suite
    from ..features.availability import PHASE1_RULE, game_availability
    from ..models.live_f1 import fit_f1_artifact
    p2 = load_phase2_config()
    frame, fh = phase2_suite.build_frame(cfg, p2, run.dim_game, run.team_game, cutoff="final", last_season=target_season - 1, groups=F1_GROUPS)
    avail = game_availability(run.dim_game, PHASE1_RULE, p2).set_index("game_id")
    known = avail["stats_available_at"].combine(avail["score_available_at"], max)
    return fit_f1_artifact(frame, known, target_season=target_season, as_of_fit=run.info.data_horizon, data_snapshot_id=run.info.snapshot_id,
                           frame_hash=fh, code_commit=commit, config_hash=p3.hash(), created_at=created_at, first_season=p3.live_first_season)
