"""Schedule/context features known before kickoff, plus a point-in-time replacement for v0's `indoor`.

v0's `indoor` reads the roof state recorded for THIS game, which for retractable roofs is decided on game day
(at-kickoff information). `indoor_prior` is the share of earlier games at the same stadium, known before the
cutoff, that were played with a dome or closed roof: fixed domes give 1, open-air stadiums 0, retractables a
fraction, and a stadium with no usable earlier game stays NaN (never filled).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pit import BuildContext, available_prefix
from .registry import register

INDOOR_ROOFS = ("dome", "closed")


def context_features(ctx: BuildContext) -> pd.DataFrame:
    t = ctx.targets
    out = pd.DataFrame(index=t["game_id"].to_numpy())
    rest_h = t["home_rest"].astype("Float64").astype("float64")
    rest_a = t["away_rest"].astype("Float64").astype("float64")
    out["rest_diff"] = (rest_h - rest_a).to_numpy()
    out["neutral_site"] = t["neutral_site"].astype("float64").to_numpy()
    out["is_playoff"] = (t["game_type"] != "REG").astype("float64").to_numpy()
    out["div_game"] = t["div_game"].astype("float64").to_numpy()
    out["indoor_prior"], out["indoor_prior_n"] = _indoor_prior(ctx)
    return out


def _indoor_prior(ctx: BuildContext):
    h = ctx.history
    h = h[h["stadium_id"].notna()]
    chain = pd.DataFrame({"stadium_id": h["stadium_id"].to_numpy(), "game_id": h["game_id"].to_numpy(),
                          "kickoff_utc": h["kickoff_utc"].to_numpy(), "known_at": h["stats_available_at"].to_numpy(),
                          "roof": h["roof"].to_numpy()})
    t = ctx.targets
    tt = pd.DataFrame({"game_id": t["game_id"].to_numpy(), "stadium_id": t["stadium_id"].to_numpy(),
                       "kickoff_utc": t["kickoff_utc"].to_numpy(), "cutoff_utc": t["cutoff_utc"].to_numpy()})
    tt = tt[tt["stadium_id"].notna()]
    cs, r = available_prefix(chain, tt, "stadium_id")
    known_roof = cs["roof"].notna().to_numpy().astype("int64")
    indoor = cs["roof"].isin(INDOOR_ROOFS).to_numpy().astype("int64")
    ck, ci = np.concatenate([[0], np.cumsum(known_roof)]), np.concatenate([[0], np.cumsum(indoor)])
    lo, hi = r["start"].to_numpy(), (r["start"] + r["n_avail"]).to_numpy()
    n = ck[hi] - ck[lo]
    share = np.where(n > 0, (ci[hi] - ci[lo]) / np.where(n > 0, n, 1), np.nan)
    s = pd.Series(share, index=tt["game_id"].to_numpy()).reindex(t["game_id"].to_numpy())
    cnt = pd.Series(n.astype("float64"), index=tt["game_id"].to_numpy()).reindex(t["game_id"].to_numpy())
    return s.to_numpy(), cnt.to_numpy()   # NaN for a game without a stadium id: missing, not zero


register(name="context", version="1", fn=context_features, tier="schedule",
         columns=("rest_diff", "neutral_site", "is_playoff", "div_game", "indoor_prior", "indoor_prior_n"),
         description="v0 schedule context (rest difference, neutral site, playoff, division) and a point-in-time indoor share",
         why="Known schedule effects (rest, neutral site); replaces at-kickoff roof state with the stadium's history")


# ------------------------------------------------------------------ F8: further schedule context
BYE_REST_DAYS = 10        # a team that has had at least this many days since its last game is coming off a bye
SHORT_REST_DAYS = 5       # four or fewer full days of rest: Thursday game after a Sunday, etc.
PRIMETIME_HOUR = 19.0     # local kickoff at or after 19:00


def _games_before(t: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Number of games each team is SCHEDULED to have played earlier in the same season (schedule knowledge, not results)."""
    order = t.sort_values(["season", "kickoff_utc", "game_id"], kind="stable")
    long = pd.concat([pd.DataFrame({"game_id": order["game_id"].to_numpy(), "season": order["season"].to_numpy(), "team": order["home_team"].to_numpy(),
                                    "pos": np.arange(len(order)), "side": "h"}),
                      pd.DataFrame({"game_id": order["game_id"].to_numpy(), "season": order["season"].to_numpy(), "team": order["away_team"].to_numpy(),
                                    "pos": np.arange(len(order)), "side": "a"})]).sort_values(["season", "team", "pos"], kind="stable")
    long["n"] = long.groupby(["season", "team"], sort=False).cumcount()
    h = long[long["side"] == "h"].set_index("game_id")["n"].reindex(t["game_id"].to_numpy()).to_numpy(dtype="float64")
    a = long[long["side"] == "a"].set_index("game_id")["n"].reindex(t["game_id"].to_numpy()).to_numpy(dtype="float64")
    return h, a


def context_extra_features(ctx: BuildContext) -> pd.DataFrame:
    t = ctx.targets
    out = pd.DataFrame(index=t["game_id"].to_numpy())
    rh = t["home_rest"].astype("Float64").astype("float64").to_numpy()
    ra = t["away_rest"].astype("Float64").astype("float64").to_numpy()
    nan_h, nan_a = np.isnan(rh), np.isnan(ra)
    out["home_bye"] = np.where(nan_h, np.nan, (rh >= BYE_REST_DAYS).astype("float64"))      # unknown rest stays NaN, never 0
    out["away_bye"] = np.where(nan_a, np.nan, (ra >= BYE_REST_DAYS).astype("float64"))
    out["home_short_week"] = np.where(nan_h, np.nan, (rh <= SHORT_REST_DAYS).astype("float64"))
    out["away_short_week"] = np.where(nan_a, np.nan, (ra <= SHORT_REST_DAYS).astype("float64"))
    et = pd.to_datetime(t["kickoff_utc"], utc=True).dt.tz_convert(ctx.asof.timezone)
    hour = (et.dt.hour + et.dt.minute / 60).to_numpy(dtype="float64")
    out["primetime"] = np.where(np.isnan(hour), np.nan, (hour >= PRIMETIME_HOUR).astype("float64"))
    out["week_index"] = t["week"].astype("float64").to_numpy()
    out["home_games_before"], out["away_games_before"] = _games_before(t)
    return out


register(name="context_additions", version="1", fn=context_extra_features, tier="schedule",
         columns=("home_bye", "away_bye", "home_short_week", "away_short_week", "primetime", "week_index",
                  "home_games_before", "away_games_before"),
         description="Further schedule context (F8): coming off a bye, short rest, primetime kickoff, week index, games already scheduled this season",
         why="Known schedule effects beyond the rest difference; also lets early-season ratings be trusted less (games before)")
