"""Orchestration for Phase 3 step S1: fit the frozen B0 pair once for a season, and run a read-only as-of prediction pass.

Nothing here scores a game, touches a reserved window, or writes a ledger. `fit_live_artifact` only fits (on seasons strictly before the
target season); `provisional_pass` builds as-of-now predictions in memory for the games that have not kicked off, for the G1 review.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd

from ..config import Config
from ..data.snapshot import SnapshotStore
from ..evaluation import phase2_suite
from ..features import pit
from ..features import provenance as prov
from ..features.availability import PHASE1_RULE, game_availability
from ..features.config import load_phase2_config
from ..models.live_b0 import fit_b0_artifact
from ..phase3_config import Phase3Cfg, load_phase3_config
from ..predictions.artifact import ModelArtifact
from ..predictions.engine import IssueContext, Outcome, build_prediction, provenance_summary
from ..provenance import git_info
from . import snapshot as snap
from .extract import B0_GROUPS, build_extracts


@dataclass(frozen=True)
class RunInputs:
    info: snap.SnapshotInfo
    dim_game: pd.DataFrame
    team_game: pd.DataFrame


def horizon_dir(cfg: Config):
    return cfg.paths.experiments / "serving" / "horizons"


def load_run_inputs(cfg: Config, store: SnapshotStore, snapshot_id: str, raw_dir) -> RunInputs:
    info = snap.read_snapshot_info(store, snapshot_id, raw_dir, horizon_dir(cfg), now=utc_now())
    t = snap.load_tables(store, snapshot_id, ("dim_game", "team_game"))
    return RunInputs(info, t["dim_game"], t["team_game"])


def code_commit(cfg: Config, *, require_clean: bool) -> str:
    g = git_info(cfg.paths.root)
    if not g["commit"]:
        raise RuntimeError("no git commit: an artifact must name the code that fitted it")
    if require_clean and g["dirty"]:
        raise RuntimeError(f"the working tree has uncommitted code changes {g['dirty_files']}; commit first so the artifact names real code")
    return g["commit"]


def fit_live_artifact(cfg: Config, p3: Phase3Cfg, run: RunInputs, *, target_season: int, created_at: datetime, commit: str) -> ModelArtifact:
    """Fit B0 once on seasons first_season .. target_season-1 using the snapshot's data. Fitting only: nothing is scored."""
    p2 = load_phase2_config()
    frame, fh = phase2_suite.build_frame(cfg, p2, run.dim_game, run.team_game, cutoff="final", last_season=target_season - 1, groups=B0_GROUPS)
    avail = game_availability(run.dim_game, PHASE1_RULE, p2).set_index("game_id")
    known = avail["stats_available_at"].combine(avail["score_available_at"], max)
    return fit_b0_artifact(frame, known, target_season=target_season, as_of_fit=run.info.data_horizon, data_snapshot_id=run.info.snapshot_id,
                           frame_hash=fh, code_commit=commit, config_hash=p3.hash(), created_at=created_at, first_season=p3.live_first_season)


@dataclass(frozen=True)
class AsofPrep:
    """Everything about one as-of point that does not depend on which model is being run: the as-of context, the schedule witness."""
    as_of: datetime
    ctx: pit.BuildContext
    witness_snapshot_id: str | None
    witness_reason: str
    witness: pd.DataFrame


def prepare_asof(cfg: Config, run: RunInputs, store: SnapshotStore, *, as_of: datetime | None = None) -> AsofPrep:
    p2 = load_phase2_config()
    as_of = as_of or run.info.data_horizon
    ctx = pit.make_asof_context(run.dim_game, as_of, p2, cfg.asof, PHASE1_RULE, team_game=run.team_game)
    wid, wdg, why = snap.find_witness(store, run.info.snapshot_id, as_of)
    wit = prov.schedule_witness(run.dim_game, wdg, list(ctx.targets["game_id"]))
    return AsofPrep(as_of, ctx, wid, why, wit)


def provisional_pass(cfg: Config, p3: Phase3Cfg, run: RunInputs, store: SnapshotStore, art: ModelArtifact, *, issued_at: datetime,
                     commit: str, role: str = "primary", prep: AsofPrep | None = None, builder=build_extracts,
                     ) -> tuple[dict[str, Outcome], dict[str, dict], dict]:
    """Predictions for every game that has not kicked off, built as of the snapshot's data horizon. In memory only.
    `builder(ctx, features, witness)` makes the input extracts (B0's by default)."""
    prep = prep or prepare_asof(cfg, run, store)
    extracts = builder(prep.ctx, art.features, prep.witness)
    issue = IssueContext(issued_at=issued_at, data_snapshot_id=run.info.snapshot_id, snapshot_created_at=run.info.created_at,
                         data_horizon=run.info.data_horizon, witness_snapshot_id=prep.witness_snapshot_id,
                         final_minutes_before_kickoff=p3.final_minutes_before_kickoff, code_commit=commit, role=role,
                         horizon_verified=run.info.horizon_verified)
    out, started = {}, []
    for gid, ex in extracts.items():
        if pd.Timestamp(ex["kickoff_utc"]) <= pd.Timestamp(issued_at):
            started.append(gid)          # kicked off before this run: nothing may be recorded for it
            continue
        out[gid] = build_prediction(art, ex, issue)
    meta = {"as_of": prep.as_of, "issued_at": issued_at, "witness_snapshot_id": prep.witness_snapshot_id, "witness_reason": prep.witness_reason,
            "n_targets": len(extracts), "started_before_issue": started,
            "n_history_games": next(iter(extracts.values()))["history"]["n_games"] if extracts else 0}
    return out, extracts, meta


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
