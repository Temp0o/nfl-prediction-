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
