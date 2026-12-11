"""Read-only official-eligibility check (the G2b dry run).

For each upcoming game it builds the prediction IN MEMORY with the same code the issuance path uses (the as-of preparation, the extract builders and
`build_prediction`, whose `decide_status` is the only place a status is chosen) and reports which rules of `rules.py` hold. It imports nothing that can
write a record, takes no file path to write to and never opens one: a check cannot create an entry, official or provisional.

Two uses, kept strictly apart in the output:

  * a REAL check: the real time, the real snapshot and its real horizon. Before a game's final cutoff this can only say "not yet open".
  * a SIMULATION: a named scenario that CLAIMS a refresh sweep time, a snapshot time and an issue time relative to each game's final cutoff, run on the
    data in hand. It answers "if the window ran like this, what would the rule say?". The claimed times are inputs to the rule, not facts; nothing it
    prints is a prediction that was issued, and nothing it builds can be written.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from ..config import Config
from ..data.asof import LeakageError
from ..data.snapshot import SnapshotStore
from ..features import provenance as prov
from ..phase3_config import Phase3Cfg
from ..predictions.artifact import ModelArtifact
from ..predictions.engine import IssueContext, build_prediction, records_defensible
from ..predictions.status import choose_as_of, final_cutoff
from ..predictions.types import utc
from . import rules, runner

ET = ZoneInfo("America/New_York")
ELIGIBLE, PROVISIONAL, WITHHELD, IMPOSSIBLE, NOT_YET = "official-eligible", "provisional", "withheld", "impossible", "not-built"


@dataclass(frozen=True)
class Timeline:
    """When the sweep verified the data, when the snapshot was completed and when the entry is issued (all UTC)."""
    issued_at: datetime
    snapshot_created_at: datetime
    data_horizon: datetime
    horizon_verified: bool = True
    witness: bool = True


@dataclass(frozen=True)
class GameCheck:
    role: str
    game_id: str
    kickoff: datetime
    final_cutoff: datetime
    window: str                          # "before" the final cutoff | "open" | "closed" (kicked off), at the (claimed) issue time
    outcome: str                         # ELIGIBLE | PROVISIONAL | WITHHELD | IMPOSSIBLE | NOT_YET
    reasons: tuple[str, ...] = ()
    rule_state: dict = field(default_factory=dict)       # rule id -> True (holds) | False (does not) | None (not evaluated)
    evidence: dict = field(default_factory=dict)
    detail: str = ""
    as_of: datetime | None = None
    timeline: Timeline | None = None


def slate_of(kickoff: datetime) -> str:
    """The US Eastern weekday of a kickoff (a Sunday-night game kicks off after midnight UTC but is still a Sunday game)."""
    return pd.Timestamp(kickoff).tz_convert(ET).strftime("%A").lower()


def window_state(issued_at: datetime, kickoff: datetime, minutes: int) -> str:
    cut = final_cutoff(kickoff, minutes)
    issued = utc(issued_at)
    return "closed" if issued >= utc(kickoff) else ("open" if issued >= cut else "before")


def _rule_state(out, exc) -> dict:
    st = {r.id: None for r in rules.RULES if r.kind == "status"}
    if exc is not None or out is None:
        return st
    if out.status == "withheld":
        if any("EstimatedAvailabilityError" in r for r in out.reasons):
            st["O13"] = False                 # withheld by the estimated-availability bound (D12), not by the input guard
        else:
            st["O10"] = False
        return st
    for r in rules.RULES:
        if r.kind == "status":
            st[r.id] = (r.reason not in out.reasons) if r.reason else True      # a rule that can only raise holds whenever nothing raised
    return st


def _evidence(ex: dict, as_of: datetime) -> dict:
    ev = {"elo": {s: (ex["elo"][s]["basis"], ex["elo"][s]["known_at"]) for s in ("home", "away")},
          "elo_stale": {s: ex["elo"][s]["stale"] for s in ("home", "away")},
          "indoor_records": ex["indoor"]["n_avail"], "indoor_disallowed": ex["indoor"].get("n_disallowed_basis", 0),
          "max_input_known_at": ex["max_input_known_at"], "games_ahead": ex["games_ahead"], "schedule_witnessed": ex["schedule_witnessed"],
          "witness_reason": ex["schedule_witness_reason"], "n_estimated_inputs": ex["n_estimated_inputs"], "bases_allowed_flag": ex["bases_allowed"],
          "estimated": (None if ex["version"] < 2 else {k: ex["availability"]["estimated"][k] for k in ("n", "n_unbounded", "max_upper_bound", "binding_game_id")}),
          "records_defensible": records_defensible(ex, utc(as_of))}
    if ex.get("ratings"):
        ev["rating_inputs"] = {"n_games": ex["ratings"]["provenance"]["n_games"], "bases": ex["ratings"]["provenance"]["bases"],
                               "allowed": ex["ratings"]["provenance"]["bases_allowed"]}
    return ev


def check_games(cfg: Config, p3: Phase3Cfg, run: runner.RunInputs, store: SnapshotStore, art: ModelArtifact, builder, *, role: str,
                timeline_for, game_ids=None, commit: str) -> list[GameCheck]:
    """One GameCheck per requested game that has not kicked off at its timeline's issue time. `timeline_for(game_row) -> Timeline`."""
    minutes = p3.final_minutes_before_kickoff
    dg = run.dim_game
    sel = dg if game_ids is None else dg[dg["game_id"].isin(list(game_ids))]
    plan, results = {}, []
    for _, g in sel.sort_values("kickoff_utc").iterrows():
        tl = timeline_for(g)
        kick = utc(g["kickoff_utc"])
        win = window_state(tl.issued_at, kick, minutes)
        if win == "closed":
            results.append(GameCheck(role, g["game_id"], kick.to_pydatetime(), final_cutoff(kick, minutes), win, NOT_YET,
                                     detail="kicked off at the (claimed) issue time: nothing can be recorded for it", timeline=tl))
            continue
        as_of = pd.Timestamp(choose_as_of(tl.issued_at, tl.data_horizon, kick, minutes))
        plan.setdefault(as_of, []).append((g, tl, kick, win))
    for as_of in sorted(plan):
        prep = runner.prepare_asof(cfg, run, store, as_of=as_of.to_pydatetime())
        extracts = builder(prep.ctx, art.features, prep.witness)
        for g, tl, kick, win in plan[as_of]:
            ex = extracts.get(g["game_id"])
            if ex is None:
                results.append(GameCheck(role, g["game_id"], kick.to_pydatetime(), final_cutoff(kick, minutes), win, WITHHELD, as_of=as_of.to_pydatetime(),
                                         detail="not a target of the as-of context", timeline=tl))
                continue
            if not tl.witness:                                    # simulate "no earlier snapshot completed before as_of"
                ex = {**ex, "schedule_witnessed": False, "schedule_witness_reason": "no_witness_snapshot"}
                wid = None
            else:
                wid = prep.witness_snapshot_id
            issue = IssueContext(issued_at=tl.issued_at, data_snapshot_id=run.info.snapshot_id, snapshot_created_at=tl.snapshot_created_at,
                                 data_horizon=tl.data_horizon, witness_snapshot_id=wid, final_minutes_before_kickoff=minutes, code_commit=commit, role=role,
                                 horizon_verified=tl.horizon_verified)
            out, exc = None, None
            try:
                out = build_prediction(art, ex, issue)
            except LeakageError as e:
                exc = e
            cut = final_cutoff(kick, minutes)
            if exc is not None:
                results.append(GameCheck(role, g["game_id"], kick.to_pydatetime(), cut, win, IMPOSSIBLE, rule_state=_rule_state(None, exc),
                                         evidence=_evidence(ex, as_of), detail=str(exc), as_of=as_of.to_pydatetime(), timeline=tl))
                continue
            outcome = {"official": ELIGIBLE, "provisional": PROVISIONAL, "withheld": WITHHELD}[out.status]
            results.append(GameCheck(role, g["game_id"], kick.to_pydatetime(), cut, win, outcome, reasons=tuple(out.reasons), rule_state=_rule_state(out, None),
                                     evidence=_evidence(ex, as_of), detail="" if out.status != "withheld" else out.reasons[0], as_of=as_of.to_pydatetime(),
                                     timeline=tl))
    return sorted(results, key=lambda c: (c.kickoff, c.game_id))


def real_timeline(run: runner.RunInputs, now: datetime):
    """The real state: the real snapshot and its real horizon, issued at the real time."""
    info = run.info
    return lambda g: Timeline(issued_at=now, snapshot_created_at=info.created_at, data_horizon=info.data_horizon, horizon_verified=info.horizon_verified)


# ------------------------------------------------------------------ simulation: named claims about the window
@dataclass(frozen=True)
class Scenario:
    name: str
    text: str
    sweep: int            # minutes after the game's final cutoff at which the OLDEST source was last verified (the data horizon)
    snapshot: int         # minutes after the cutoff at which the snapshot was completed
    issue: int            # minutes after the cutoff at which the entry is issued (the window closes at 90)
    verified: bool = True
    witness: bool = True
    expect: str = ELIGIBLE


SCENARIOS = (
    Scenario("on_time", "full sweep 1 min after the cutoff, snapshot at +3, issued at +5", 1, 3, 5, expect=ELIGIBLE),
    Scenario("late_in_window", "full sweep at +60, snapshot at +62, issued at +80 (inside the window, 10 minutes before kickoff)", 60, 62, 80, expect=ELIGIBLE),
    Scenario("sweep_before_cutoff", "last full sweep finished 10 min BEFORE the cutoff; snapshot at +3, issued at +5", -10, 3, 5, expect=PROVISIONAL),
    Scenario("partial_sweep", "one source last verified 3 h before the cutoff although the rest were re-verified after it (the horizon is the minimum)", -180, 3, 5,
             expect=PROVISIONAL),
    Scenario("snapshot_before_cutoff", "snapshot completed 5 min before the cutoff, entry issued at +5", -6, -5, 5, expect=PROVISIONAL),
    Scenario("legacy_horizon", "snapshot only carries a latest-fetch horizon (version 1 file); timeline otherwise perfect", 1, 3, 5, verified=False, expect=PROVISIONAL),
    Scenario("no_witness", "no earlier snapshot to witness the schedule; timeline otherwise perfect", 1, 3, 5, witness=False, expect=PROVISIONAL),
    Scenario("issued_before_snapshot", "entry claims to be issued at +5 from a snapshot completed at +6", 1, 6, 5, expect=IMPOSSIBLE),
    Scenario("issued_after_kickoff", "entry issued at +90 (kickoff): the window has closed", 1, 3, 90, expect=NOT_YET),
)


def simulate(cfg: Config, p3: Phase3Cfg, run: runner.RunInputs, store: SnapshotStore, art: ModelArtifact, builder, *, role: str, scenario: Scenario,
             game_ids, commit: str) -> list[GameCheck]:
    """Run `scenario` for each game against its own final cutoff. The run's snapshot id is replaced by a name no real snapshot has, so the schedule witness
    is the most recent REAL snapshot completed before the cutoff, exactly as in a real window where the issuing snapshot is a new one."""
    minutes = p3.final_minutes_before_kickoff
    sim_run = dataclasses.replace(run, info=dataclasses.replace(run.info, snapshot_id="snap-simulated"))

    def timeline_for(g) -> Timeline:
        cut = final_cutoff(g["kickoff_utc"], minutes)
        t = lambda m: (cut + timedelta(minutes=m))                                      # noqa: E731
        return Timeline(issued_at=t(scenario.issue), snapshot_created_at=t(scenario.snapshot), data_horizon=t(scenario.sweep),
                        horizon_verified=scenario.verified, witness=scenario.witness)
    return check_games(cfg, p3, sim_run, store, art, builder, role=role, timeline_for=timeline_for, game_ids=game_ids, commit=commit)


def upcoming(run: runner.RunInputs, now: datetime, *, week: int | None = None, slate: str = "all") -> pd.DataFrame:
    """Games that have not kicked off at `now`: the next week with unplayed games (or `week`), optionally one US-Eastern weekday only."""
    dg = run.dim_game
    todo = dg[pd.to_datetime(dg["kickoff_utc"], utc=True) > utc(now)]
    if todo.empty:
        return todo
    if week is None:
        first = todo.sort_values("kickoff_utc").iloc[0]
        todo = todo[(todo["season"] == first["season"]) & (todo["week"] == first["week"])]
    else:
        todo = todo[todo["week"] == week]
    if slate != "all":
        todo = todo[[slate_of(k) == slate for k in todo["kickoff_utc"]]]
    return todo.sort_values("kickoff_utc")
