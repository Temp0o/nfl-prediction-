"""Issue predictions for one snapshot: B0 (primary) first and on its own, then the frozen shadow (docs/PHASE3_PLAN.md section 9, amended S2).

For every game that has not kicked off, each role builds its prediction as of the right moment: the game's FINAL cutoff (kickoff minus 90
minutes) when this run can honestly be official (issued at or after the cutoff, with a snapshot whose data reaches the cutoff), otherwise the
snapshot's data horizon (a provisional, as-of-now prediction). Each role builds its own as-of context and extracts and writes to its own ledger;
the shadow runs only after B0 has been written, inside its own error boundary, so nothing it does can change or block a B0 entry.

Official entries are written only when `config/serving.toml [issuance] official_enabled` is true (the G2 hold) AND the ledger holds the rollout marker
AND the game's slate was armed before its window opened (decision D15). Otherwise a game that would have been official is reported as HELD, with the
reason, and nothing is written for it: a held window is an intended outcome, not a failure.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import pandas as pd

from ..config import Config
from ..data.snapshot import SnapshotStore
from ..phase3_config import Phase3Cfg
from ..predictions.artifact import ModelArtifact
from ..predictions.engine import IssueContext, build_prediction
from ..predictions.status import choose_as_of, final_cutoff
from ..predictions.types import iso, utc
from . import ledger as lg
from . import rollout, runner


@dataclass
class RoleResult:
    role: str
    model_id: str = ""
    written: list = field(default_factory=list)          # (game_id, status, prediction_id)
    already_recorded: list = field(default_factory=list)
    held_official: list = field(default_factory=list)    # official-eligible games not written because their window is held (issuance off, no rollout, not armed)
    held_why: dict = field(default_factory=dict)         # game_id -> why it is held
    withheld: list = field(default_factory=list)         # (game_id, reason)
    started: list = field(default_factory=list)
    skipped_scope: int = 0
    error: str | None = None
    seconds: float = 0.0


def _recorded(entries: list[dict], pred) -> bool:
    return any(e["kind"] == "prediction" and e["game_id"] == pred.game_id and e["prediction"]["data_snapshot_id"] == pred.data_snapshot_id
               and e["prediction"]["as_of"] == iso(pred.as_of) and e["prediction"]["model_id"] == pred.model_id for e in entries)


def official_hold_reason(ledger: lg.Ledger, entries: list[dict], pred) -> str | None:
    """Why an official-eligible prediction must not be written (None if its window is an expected production window). The ledger refuses the same cases."""
    if not ledger.policy.official_enabled:
        return "official issuance is held (official_enabled = false)"
    cls = rollout.classify(entries, pred.game_id, iso(pred.kickoff_utc), pred.kickoff_utc - lg.pd_minutes(ledger.policy.final_minutes_before_kickoff))
    return None if cls == rollout.EXPECTED else rollout.EXPLAIN[cls]


def issue_role(cfg: Config, p3: Phase3Cfg, run: runner.RunInputs, store: SnapshotStore, ledger: lg.Ledger, art: ModelArtifact, builder, *,
               commit: str, scope: str = "all", dry_run: bool = False) -> RoleResult:
    t0 = time.time()
    res = RoleResult(ledger.role, art.model_id)
    clock = ledger.clock
    plan_time = utc(clock.now())
    dg = run.dim_game
    open_games = dg[pd.to_datetime(dg["kickoff_utc"], utc=True) > plan_time]
    minutes = p3.final_minutes_before_kickoff
    groups: dict = {}
    for _, g in open_games.iterrows():
        a = choose_as_of(plan_time, run.info.data_horizon, g["kickoff_utc"], minutes)
        groups.setdefault(pd.Timestamp(a), []).append(g["game_id"])
    existing = ledger.entries()
    for as_of in sorted(groups):
        ids = groups[as_of]
        prep = runner.prepare_asof(cfg, run, store, as_of=as_of.to_pydatetime())      # this role's own context: nothing is shared with the other role
        extracts = builder(prep.ctx, art.features, prep.witness)
        for gid in ids:
            ex = extracts.get(gid)
            if ex is None:
                res.withheld.append((gid, "not a target of the as-of context"))
                continue
            now = utc(clock.now())
            if pd.Timestamp(ex["kickoff_utc"]) <= now:
                res.started.append(gid)
                continue
            issue = IssueContext(issued_at=now, data_snapshot_id=run.info.snapshot_id, snapshot_created_at=run.info.created_at,
                                 data_horizon=run.info.data_horizon, witness_snapshot_id=prep.witness_snapshot_id,
                                 final_minutes_before_kickoff=minutes, code_commit=commit, role=ledger.role,
                                 horizon_verified=run.info.horizon_verified)
            out = build_prediction(art, ex, issue)
            if out.prediction is None:
                res.withheld.append((gid, "; ".join(out.reasons)))
                continue
            pred = out.prediction
            if pred.status == "official":
                why = official_hold_reason(ledger, existing, pred)
                if why is not None:
                    res.held_official.append(gid)
                    res.held_why[gid] = why
                    continue
            if scope == "next" and (pred.games_ahead_home or pred.games_ahead_away):
                res.skipped_scope += 1
                continue
            if pred.status == "provisional" and _recorded(existing, pred):
                res.already_recorded.append(gid)
                continue
            if dry_run:
                res.written.append((gid, pred.status, pred.prediction_id + " (dry run)"))
                continue
            e = ledger.append_prediction(pred, ex, art, horizon_basis=run.info.horizon_basis)
            existing.append(e)
            res.written.append((gid, pred.status, pred.prediction_id))
    res.seconds = time.time() - t0
    return res


def issue_all(cfg: Config, p3: Phase3Cfg, run: runner.RunInputs, store: SnapshotStore, ledgers: dict, arts: dict, builders: dict, *,
              commit: str, scope: str = "all", dry_run: bool = False) -> dict[str, RoleResult]:
    """B0 first; the shadow second and independently. An exception in the shadow is reported, never raised into the primary's result."""
    out: dict[str, RoleResult] = {}
    out["primary"] = issue_role(cfg, p3, run, store, ledgers["primary"], arts["primary"], builders["primary"], commit=commit, scope=scope, dry_run=dry_run)
    try:
        out["shadow"] = issue_role(cfg, p3, run, store, ledgers["shadow"], arts["shadow"], builders["shadow"], commit=commit, scope=scope, dry_run=dry_run)
    except Exception as e:                              # noqa: BLE001 - the shadow must never take the primary down with it
        out["shadow"] = RoleResult("shadow", arts["shadow"].model_id, error=f"{type(e).__name__}: {e}")
    return out
