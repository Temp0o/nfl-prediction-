"""Non-quarterback injury burden at the final cutoff (R2; docs/research/PREREG_R2_INJURY_BURDEN_2026-12-15.md).

For each side of a target game: the sum over players of (status weight) x (position weight), taken from the latest report row of each
player known STRICTLY before the game's cutoff (`known_at < cutoff`) whose `known_at_basis` is `source_timestamp` or `first_seen_live`.
Quarterbacks are excluded (F9/F10 cover them). Weights are fixed in advance and not tuned.

Missing is unknown, never healthy: a side whose report is not available at the cutoff (no rows, untimed rows, no row known before the
cutoff, 2009, no usable non-quarterback row) is NaN, never 0. Reads nothing but `ctx.targets` and `ctx.injuries`: no actual starter, no
game-day inactive list, no market data, no I/O.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pit import BuildContext
from .registry import register

ALLOWED_BASIS = ("source_timestamp", "first_seen_live")
STATUS_WEIGHT = {"OUT": 1.0, "DOUBTFUL": 0.75, "QUESTIONABLE": 0.25, "IR": 1.0, "PUP": 1.0, "SUSPENDED": 1.0}   # anything else (PROBABLE, NOTE, null): 0
POSITION_WEIGHT = {"OL": 1.0, "DL": 1.0, "LB": 0.8, "DB": 0.8, "WR": 0.8, "TE": 0.6, "RB": 0.6, "ST": 0.3}
UNKNOWN_POSITION_WEIGHT = 0.5   # UNKNOWN, null, or any label not listed above
EXCLUDED_POSITION = "QB"
COLUMNS = ("inj_burden_home", "inj_burden_away")


def _status_weight(s: pd.Series) -> np.ndarray:
    return s.astype("string").str.strip().str.upper().map(STATUS_WEIGHT).fillna(0.0).to_numpy(dtype="float64")


def _position_weight(s: pd.Series) -> np.ndarray:
    return s.astype("string").str.strip().str.upper().map(POSITION_WEIGHT).fillna(UNKNOWN_POSITION_WEIGHT).to_numpy(dtype="float64")


def _burden_by_side(ctx: BuildContext) -> pd.DataFrame:
    """One row per (game_id, team) with a usable report: its burden. Absent rows mean missing."""
    if ctx.injuries is None:
        return pd.DataFrame(columns=["game_id", "team", "burden"])
    status, rows = ctx.injuries
    ok = status.loc[status["availability"] == "available", ["game_id", "team"]].drop_duplicates()
    need = {"game_id", "team", "gsis_id", "position_group", "report_status", "known_at", "known_at_basis"}
    if not need <= set(rows.columns):
        raise ValueError(f"injury rows lack columns {sorted(need - set(rows.columns))}")
    cut = ctx.targets[["game_id", "cutoff_utc"]]
    # The target game's own cutoff is the only one used. Rows from `injuries_asof` already carry a `cutoff_utc` column; it is dropped so
    # that a merge cannot rename both columns, and so that a row's own copy can never loosen the rule.
    r = rows.drop(columns=["cutoff_utc"], errors="ignore").merge(ok, on=["game_id", "team"], how="inner") \
            .merge(cut, on="game_id", how="inner", validate="m:1")
    r = r[r["known_at"].notna() & r["known_at_basis"].isin(ALLOWED_BASIS) & (r["known_at"] < r["cutoff_utc"])].copy()
    r["_sw"], r["_pw"] = _status_weight(r["report_status"]), _position_weight(r["position_group"])
    r["_w"] = r["_sw"] * r["_pw"]
    # latest row per player; among rows given here, a tie on known_at keeps the smaller weight. On the real path `injuries_asof` has already
    # kept one row per player (its own sort), so this rule is reached only by other callers; 2010-2015 has no such tie (review rev7).
    r = r.sort_values(["game_id", "team", "gsis_id", "known_at", "_w"], ascending=[True, True, True, True, False], kind="stable")
    r = r.drop_duplicates(["game_id", "team", "gsis_id"], keep="last")
    pos = r["position_group"].astype("string").str.strip().str.upper()
    r = r[(pos != EXCLUDED_POSITION).fillna(True).to_numpy()]
    return r.groupby(["game_id", "team"], as_index=False).agg(burden=("_w", "sum"))


def injury_burden(ctx: BuildContext) -> pd.DataFrame:
    b = _burden_by_side(ctx).set_index(["game_id", "team"])["burden"]
    t = ctx.targets
    gid = t["game_id"].to_numpy()
    home = b.reindex(pd.MultiIndex.from_arrays([gid, t["home_team"].to_numpy()])).to_numpy(dtype="float64")
    away = b.reindex(pd.MultiIndex.from_arrays([gid, t["away_team"].to_numpy()])).to_numpy(dtype="float64")
    out = pd.DataFrame(index=gid)
    out["inj_burden_home"], out["inj_burden_away"] = home, away
    return out


register(name="injury_burden", version="1", fn=injury_burden, tier="mixed", columns=COLUMNS,
         description="Non-quarterback injury burden of each side (R2): sum of report-status weight x position weight over each player's latest report row "
                     "known strictly before the final cutoff (Out 1, Doubtful 0.75, Questionable 0.25; OL/DL 1, LB/DB/WR 0.8, TE/RB 0.6, K/P/LS 0.3, unknown 0.5). "
                     "NaN when no usable timed report exists, never 0. No actual starters, no game-day inactives",
         why="The market prices injury news and B0 lacks it; the timestamped reports are the one point-in-time source not yet used outside the quarterback")
