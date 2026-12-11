"""Availability bases and per-record provenance for point-in-time predictions (docs/PHASE3_PLAN.md section 9.1).

A prediction may only use records whose availability is *defensible per record*. Every record that reaches a feature carries a
`basis` from a CLOSED registry and a `known_at`; the provenance table produced here lists them, so `max_input_known_at` is computed
from the records that were actually used, never supplied from outside.

Bases:
  rule_event_lag            event time observed in the data (play-by-play last play) + a documented conservative lag (modelled, not observed)
  rule_event_lag_estimated  the same rule, but the event time is itself a fallback estimate. Usable only when a conservative UPPER BOUND on its
                            availability (`estimated_upper_bound`, decision D12) is strictly before as_of; otherwise the prediction is withheld
  source_timestamp          the source's own timestamp for the record
  observed_live             our own refresh ledger: first seen in a genuine refresh (never the first copy of a file)
  schedule_witnessed        schedule/static facts that an EARLIER snapshot (completed before as_of) holds with identical values
  initial_load_backfill     a timestamp taken from the first copy of a file: NEVER evidence of availability
  none                      availability cannot be established

`data_horizon` (how current a snapshot's sources were verified to be; see serving/horizon.py) bounds what the data can CONTAIN. It says nothing
about when any record first became available: a first copy (`initial_load`) or a later "unchanged" confirmation is never a `known_at`, and
`known_at_from_fetch` refuses to turn an initial_load fetch time into one. This module does not know the horizon or the confirmations exist.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.asof import LeakageError, assert_known_by
from ..phase3_config import EstimatedRule, load_phase3_config
from ..provenance import stable_hash
from . import elo as _elo
from .pit import BuildContext, available_prefix, last_available, to_ns

RULE_EVENT_LAG = "rule_event_lag"
RULE_EVENT_LAG_ESTIMATED = "rule_event_lag_estimated"
SOURCE_TIMESTAMP = "source_timestamp"
OBSERVED_LIVE = "observed_live"
SCHEDULE_WITNESSED = "schedule_witnessed"
INITIAL_LOAD_BACKFILL = "initial_load_backfill"
NONE = "none"

BASES = (RULE_EVENT_LAG, RULE_EVENT_LAG_ESTIMATED, SOURCE_TIMESTAMP, OBSERVED_LIVE, SCHEDULE_WITNESSED, INITIAL_LOAD_BACKFILL, NONE)
ALLOWED_OFFICIAL = frozenset({RULE_EVENT_LAG, RULE_EVENT_LAG_ESTIMATED, SOURCE_TIMESTAMP, OBSERVED_LIVE, SCHEDULE_WITNESSED})
NEVER_EVIDENCE = frozenset({INITIAL_LOAD_BACKFILL, NONE})

_RESULT_BASIS = {"rule_game_end_plus_buffer": RULE_EVENT_LAG, "rule_kickoff_plus_fallback": RULE_EVENT_LAG_ESTIMATED,
                 "observed_ingest": OBSERVED_LIVE}

_NO_BOUND = np.iinfo("int64").max          # an estimated record whose upper bound cannot be computed: never "before" any cutoff
_NOT_ESTIMATED = np.iinfo("int64").min

SCHEDULE_FIELDS = ("season", "week", "game_type", "home_team", "away_team", "kickoff_utc", "stadium_id", "neutral_site", "div_game",
                   "home_rest", "away_rest")


class BackfillNotEvidence(LeakageError):
    """A timestamp from the first copy of a file (initial_load) was offered as proof that a record was available."""


def basis_of_result(result_available_basis: pd.Series) -> pd.Series:
    """Phase 1 `result_available_basis` -> registry basis. Anything unrecognised is `none` (unavailable), never guessed."""
    return result_available_basis.map(_RESULT_BASIS).fillna(NONE)


def known_at_from_fetch(fetch_kind: str, fetched_at) -> pd.Timestamp:
    """The ONLY sanctioned way to derive a `known_at` from raw-file fetch metadata. A refresh fetch time is genuine first-seen evidence;
    an initial_load fetch time is not (we cannot know when that data first existed), so it raises."""
    if fetch_kind != "refresh":
        raise BackfillNotEvidence(f"fetch_kind {fetch_kind!r} is not evidence of when a record first became available; "
                                  "only a genuine refresh observation is")
    return pd.Timestamp(fetched_at).tz_convert("UTC") if pd.Timestamp(fetched_at).tzinfo else pd.Timestamp(fetched_at, tz="UTC")


# ------------------------------------------------------------------ estimated availability (decision D12)
def estimated_upper_bound(kickoff_utc: pd.Series, kickoff_estimated: pd.Series, gameday: pd.Series, rule: EstimatedRule) -> pd.Series:
    """Conservative UPPER BOUND on when a game's result could have become available, for a record whose game end is only estimated.

    bound = latest possible kickoff + rule.max_event_hours + rule.lag_hours. The latest possible kickoff is the stored kickoff, except when the
    kickoff itself was a flagged default (the source had no kick time): then it is gameday 00:00 UTC + rule.kickoff_slack_hours, which no real
    kickoff on that date can exceed (local midnight at UTC-12), and never earlier than the stored default. NaT where the bound cannot be computed
    (no kickoff, or a flagged kickoff with no game day): a missing bound is treated as NOT established, never as zero."""
    ko = pd.to_datetime(kickoff_utc, utc=True)
    est = kickoff_estimated.fillna(True).astype(bool)                         # an unknown flag is treated as an estimated kickoff
    day = pd.to_datetime(gameday, errors="coerce")
    day = day.dt.tz_localize("UTC") if day.dt.tz is None else day.dt.tz_convert("UTC")
    late = pd.concat([ko, day + pd.Timedelta(hours=rule.kickoff_slack_hours)], axis=1).max(axis=1, skipna=False)
    latest = ko.where(~est, late)
    return latest + pd.Timedelta(hours=rule.max_event_hours + rule.lag_hours)


# ------------------------------------------------------------------ games ahead
def games_ahead(ctx: BuildContext) -> pd.DataFrame:
    """Per target game and side: how many of that team's scheduled games earlier in the same season had NO result at the cutoff
    (not played in the data, or ended at/after the cutoff). Separate from `elo_*_stale` (result exists but is not yet available under
    the 36-hour rule). Elo is never rolled forward through these games; the count only labels the prediction a projection."""
    if ctx.schedule is None:
        raise ValueError("games_ahead needs an as-of context (make_asof_context)")
    s = ctx.schedule
    t = ctx.targets
    cutoff = pd.Timestamp(t["cutoff_utc"].iloc[0]) if len(t) else None
    ended = s["is_played"].fillna(False).astype(bool) & (s["game_end_utc"] < cutoff if cutoff is not None else False)
    long = pd.concat([
        pd.DataFrame({"game_id": s["game_id"].to_numpy(), "team": s["home_team"].to_numpy(), "season": s["season"].to_numpy(),
                      "kickoff_utc": s["kickoff_utc"].to_numpy(), "open": (~ended).to_numpy()}),
        pd.DataFrame({"game_id": s["game_id"].to_numpy(), "team": s["away_team"].to_numpy(), "season": s["season"].to_numpy(),
                      "kickoff_utc": s["kickoff_utc"].to_numpy(), "open": (~ended).to_numpy()})])
    long = long.sort_values(["season", "team", "kickoff_utc", "game_id"], kind="stable").reset_index(drop=True)
    long["before"] = long.groupby(["season", "team"], sort=False)["open"].cumsum() - long["open"].astype(int)
    key = long.set_index(["game_id", "team"])["before"]
    out = pd.DataFrame(index=t["game_id"].to_numpy())
    for side in ("home", "away"):
        idx = pd.MultiIndex.from_arrays([t["game_id"].to_numpy(), t[f"{side}_team"].to_numpy()])
        out[f"games_ahead_{side}"] = key.reindex(idx).to_numpy(dtype="float64")
    if out.isna().any().any():
        raise LeakageError("a target game is missing from the schedule used for games_ahead")
    return out.astype("int64")


# ------------------------------------------------------------------ provenance table
def _latest(df: pd.DataFrame, cols) -> pd.Series:
    """Row-wise latest of several tz-aware time columns; NaT where every column is NaT."""
    floor = np.iinfo("int64").min
    arr = np.vstack([np.where(df[c].isna().to_numpy(), floor, pd.to_datetime(df[c], utc=True).astype("int64").to_numpy()) for c in cols])
    best = arr.max(axis=0)
    return pd.Series(pd.to_datetime(np.where(best == floor, np.iinfo("int64").min, best), utc=True), index=df.index)


def provenance_table(ctx: BuildContext, rule: EstimatedRule | None = None) -> pd.DataFrame:
    """One row per target game: where every Elo and indoor-prior input came from, its basis and `known_at`, how many snapshot rows were
    excluded because they became available at or after the cutoff, and `max_input_known_at` COMPUTED from the records used.
    For every record that rests on an ESTIMATED availability time, the table also carries its conservative upper bound (decision D12) and counts those
    whose bound is not strictly before the cutoff. Raises LeakageError if any used record is known at or after its cutoff."""
    rule = rule or load_phase3_config().estimated_rule
    t, hist = ctx.targets, ctx.history
    chain = _elo.elo_chain(hist)
    chain_long = _elo._long(hist, chain, "score_available_at")
    basis_of = dict(zip(hist["game_id"], basis_of_result(hist["result_available_basis"])))
    ub_of = dict(zip(hist["game_id"], estimated_upper_bound(hist["kickoff_utc"], hist["kickoff_estimated"], hist["gameday"], rule)))
    out = pd.DataFrame(index=t["game_id"].to_numpy())
    out["cutoff_utc"] = t["cutoff_utc"].to_numpy()
    known_cols = []
    for side in ("home", "away"):
        tl = pd.DataFrame({"game_id": t["game_id"].to_numpy(), "team": t[f"{side}_team"].to_numpy(),
                           "kickoff_utc": t["kickoff_utc"].to_numpy(), "cutoff_utc": t["cutoff_utc"].to_numpy()})
        src = last_available(chain_long, tl)
        out[f"elo_{side}_src_game"] = src["src_game_id"].to_numpy()
        out[f"elo_{side}_src_known_at"] = pd.to_datetime(src["src_known_at"].to_numpy(), utc=True)
        out[f"elo_{side}_src_basis"] = [basis_of.get(g, NONE) if g is not None and g == g else NONE for g in src["src_game_id"]]
        out[f"elo_{side}_stale"] = src["n_unseen"].to_numpy()
        known_cols.append(f"elo_{side}_src_known_at")
        is_est = (out[f"elo_{side}_src_basis"] == RULE_EVENT_LAG_ESTIMATED).to_numpy()
        ub = pd.to_datetime([ub_of.get(g, pd.NaT) if e else pd.NaT for g, e in zip(src["src_game_id"], is_est)], utc=True)
        out[f"elo_{side}_src_upper_bound"] = ub
        out[f"elo_{side}_src_unbounded"] = is_est & (pd.isna(ub) | (ub >= out["cutoff_utc"].to_numpy()))

    # indoor prior: the stadium's earlier games whose result was available at the cutoff
    h = hist[hist["stadium_id"].notna()]
    h_basis = basis_of_result(h["result_available_basis"])
    est = (h_basis == RULE_EVENT_LAG_ESTIMATED).to_numpy().astype("int64")
    bad = (~h_basis.isin(list(ALLOWED_OFFICIAL))).to_numpy().astype("int64")          # a record whose availability is not defensibly established
    h_ub = estimated_upper_bound(h["kickoff_utc"], h["kickoff_estimated"], h["gameday"], rule)
    ub_ns = np.where(est == 1, np.where(h_ub.isna().to_numpy(), _NO_BOUND, to_ns(h_ub.fillna(pd.Timestamp("1970-01-01", tz="UTC")))), _NOT_ESTIMATED)
    chain_s = pd.DataFrame({"stadium_id": h["stadium_id"].to_numpy(), "game_id": h["game_id"].to_numpy(),
                            "kickoff_utc": h["kickoff_utc"].to_numpy(), "known_at": h["stats_available_at"].to_numpy(), "est": est, "bad": bad,
                            "ub_ns": ub_ns})
    tt = pd.DataFrame({"game_id": t["game_id"].to_numpy(), "stadium_id": t["stadium_id"].to_numpy(),
                       "kickoff_utc": t["kickoff_utc"].to_numpy(), "cutoff_utc": t["cutoff_utc"].to_numpy()})
    tt = tt[tt["stadium_id"].notna()]
    ind_n = pd.Series(0, index=out.index, dtype="int64")
    ind_est = pd.Series(0, index=out.index, dtype="int64")
    ind_bad = pd.Series(0, index=out.index, dtype="int64")
    ind_max = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    ind_ub = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    ind_unb = pd.Series(0, index=out.index, dtype="int64")
    ind_ids = pd.Series([[] for _ in range(len(out))], index=out.index, dtype="object")
    if len(tt) and len(chain_s):
        cs, r = available_prefix(chain_s, tt, "stadium_id")
        lo, hi = r["start"].to_numpy(), (r["start"] + r["n_avail"]).to_numpy()
        cest = np.concatenate([[0], np.cumsum(cs["est"].to_numpy())])
        cbad = np.concatenate([[0], np.cumsum(cs["bad"].to_numpy())])
        ids = tt["game_id"].to_numpy()
        ind_n = pd.Series(hi - lo, index=ids).reindex(out.index).fillna(0).astype("int64")
        ind_est = pd.Series(cest[hi] - cest[lo], index=ids).reindex(out.index).fillna(0).astype("int64")
        ind_bad = pd.Series(cbad[hi] - cbad[lo], index=ids).reindex(out.index).fillna(0).astype("int64")
        last = np.where(hi > lo, hi - 1, 0)
        mk = pd.Series(pd.to_datetime(cs["known_at"].to_numpy()[last], utc=True))
        mk[hi <= lo] = pd.NaT
        ind_max = pd.Series(mk.to_numpy(), index=ids).reindex(out.index)
        # D12: the estimated roof-history records the prediction relied on, their latest upper bound, and how many are not bounded before the cutoff
        ub_arr, est_arr, gid_arr = cs["ub_ns"].to_numpy(), cs["est"].to_numpy(), cs["game_id"].to_numpy()
        cut = to_ns(tt["cutoff_utc"])
        for j, gid in enumerate(ids):
            if hi[j] > lo[j] and cest[hi[j]] > cest[lo[j]]:
                sel = est_arr[lo[j]:hi[j]] == 1
                u = ub_arr[lo[j]:hi[j]][sel]
                ind_ids.at[gid] = [str(x) for x in gid_arr[lo[j]:hi[j]][sel]]
                ind_unb.at[gid] = int(((u == _NO_BOUND) | (u >= cut[j])).sum())
                finite = u[u != _NO_BOUND]
                ind_ub.at[gid] = pd.Timestamp(int(finite.max()), tz="UTC") if len(finite) else pd.NaT
    out["indoor_n_avail"], out["indoor_max_known_at"], out["indoor_n_estimated"] = ind_n.to_numpy(), ind_max.to_numpy(), ind_est.to_numpy()
    out["indoor_n_disallowed_basis"] = ind_bad.to_numpy()
    out["indoor_est_ids"], out["indoor_est_upper_bound"], out["indoor_est_unbounded"] = ind_ids.to_numpy(), ind_ub.to_numpy(), ind_unb.to_numpy()
    known_cols.append("indoor_max_known_at")

    # games that ended before the cutoff but whose result was not yet available (the 36-hour rule): present, excluded by the availability filter
    k = np.sort(to_ns(hist["score_available_at"])) if len(hist) else np.array([], dtype="int64")
    out["n_history_after_cutoff"] = len(k) - np.searchsorted(k, to_ns(t["cutoff_utc"]), side="left") if len(t) else 0
    # played games the snapshot holds that had not even ended at the cutoff: dropped from the context before any feature runs
    s = ctx.schedule
    out["n_snapshot_rows_after_as_of"] = (int((s["is_played"].fillna(False).astype(bool) & (s["game_end_utc"] >= t["cutoff_utc"].iloc[0])).sum())
                                          if s is not None and len(t) else 0)

    out["max_input_known_at"] = _latest(out, known_cols)
    bases = out[["elo_home_src_basis", "elo_away_src_basis"]]
    out["n_estimated_inputs"] = (bases == RULE_EVENT_LAG_ESTIMATED).sum(axis=1).to_numpy() + out["indoor_n_estimated"].to_numpy()
    out["estimated_n_unbounded"] = (out["elo_home_src_unbounded"].astype("int64") + out["elo_away_src_unbounded"].astype("int64") + out["indoor_est_unbounded"]).to_numpy()
    out["bases_allowed"] = (bases.isin(list(ALLOWED_OFFICIAL)).all(axis=1) & (out["indoor_n_disallowed_basis"] == 0)).to_numpy()
    assert_known_by(out.dropna(subset=["max_input_known_at"]), "max_input_known_at", "cutoff_utc")
    return out


def history_fingerprint(ctx: BuildContext) -> tuple[int, str]:
    """(count, short hash) of the played games whose result was available strictly before as_of: the exact set the Elo chain may read.
    Stored in the input extract so an audit can tell whether the same history is still what the snapshot yields at as_of."""
    if ctx.targets.empty:
        return 0, stable_hash([], 16)
    cutoff = pd.Timestamp(ctx.targets["cutoff_utc"].iloc[0])
    h = ctx.history
    ids = sorted(h.loc[h["score_available_at"] < cutoff, "game_id"].astype(str))
    return len(ids), stable_hash(ids, 16)


# ------------------------------------------------------------------ schedule witness
def schedule_hash(row: dict) -> str:
    return stable_hash({k: ("NA" if v is None or (isinstance(v, float) and v != v) or v is pd.NA or v is pd.NaT else str(v))
                        for k, v in sorted(row.items())}, 16)


def _norm(df: pd.DataFrame, fields) -> pd.DataFrame:
    d = df.set_index("game_id")[list(fields)].copy()
    d["kickoff_utc"] = pd.to_datetime(d["kickoff_utc"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return d.astype("object").where(d.notna(), "NA").astype(str)


def schedule_witness(issue_dim_game: pd.DataFrame, witness_dim_game: pd.DataFrame | None, game_ids, fields=SCHEDULE_FIELDS) -> pd.DataFrame:
    """Are the schedule facts a prediction used the same in a snapshot completed BEFORE as_of? Schedule attributes are overwritten in place,
    so their current value need not be their value at as_of. Returns, per game id: `witnessed` (identical values), `reason`, and the hash of the
    values used. No witness at all -> nothing is witnessed."""
    ids = list(game_ids)
    cur = _norm(issue_dim_game[issue_dim_game["game_id"].isin(ids)], fields)
    out = pd.DataFrame({"witnessed": False, "reason": "no_witness_snapshot", "schedule_hash": ""}, index=cur.index)
    out["schedule_hash"] = [schedule_hash(r) for r in cur.to_dict("records")]
    if witness_dim_game is None:
        return out
    wit = _norm(witness_dim_game[witness_dim_game["game_id"].isin(ids)], fields)
    for gid in out.index:
        if gid not in wit.index:
            out.loc[gid, "reason"] = "absent_in_witness"
            continue
        diff = [f for f in fields if cur.loc[gid, f] != wit.loc[gid, f]]
        out.loc[gid, "witnessed"] = not diff
        out.loc[gid, "reason"] = "witnessed" if not diff else "changed_after_witness: " + ",".join(diff)
    return out
