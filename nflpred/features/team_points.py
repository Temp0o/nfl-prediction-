"""T1 expected points: the points ridge read out as expected home and away points (docs/PHASE3_PLAN.md sections 7 and 7.1).

The Phase 2 ratings machinery fits  y = mu + eta*h + o[offence] + d[defence]  (`ratings.fit_offdef`) and its `ratings_table` keeps only the team terms,
because its consumers needed a difference. The total needs mu as well, and `ratings_table` is not changed (the frozen F1/B0 parity depends on its columns),
so this module re-uses the same observations, grouping, decay weights and ridge fit and reads out the expected points directly:

    H = mu + eta*(not neutral) + o[home] + d[away]        A = mu - eta*(not neutral) + o[away] + d[home]        T = H + A        M = H - A

The readout is direct (no calibration layer on top), so the grid of section 7 is the only tuned knob. A target game's fit uses exactly the observations whose
availability time is strictly before that game's cutoff (the same grouping as `ratings_table`), so the 36-hour result rule and every as-of guarantee carry over.
Decay ages are measured from the earliest cutoff of the group of targets that share an available set (as `ratings_table` does), so a target's value depends on which other
targets are built with it: always build a whole season's targets together (the S5 study does), never one game at a time, when a number is to be reproduced or audited.
Nothing here reads a market column, the target game's own outcome, or any other file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import ratings
from .pit import BuildContext, to_ns
from .ratings import Obs, RatingSpec

COLUMNS = ("mu", "eta", "o_home", "d_home", "o_away", "d_away", "n_home", "n_away", "home_pts", "away_pts", "total", "margin", "fit_max_avail_ns")


def points_spec(half_life_days: float, season_carry: float, lam: float, max_seasons_back: int = 4) -> RatingSpec:
    return RatingSpec("t1", "offdef", "points", "score", float(half_life_days), float(season_carry), float(lam), int(max_seasons_back))


def points_observations(ctx: BuildContext, tidx: dict[str, int]) -> Obs:
    """One observation per team-game (points scored by an offence against a defence), available at the score time."""
    return ratings.offdef_observations(ctx, "points", "score", tidx)


def expected_points_table(obs: Obs, spec: RatingSpec, targets: pd.DataFrame, tidx: dict[str, int]) -> pd.DataFrame:
    """Expected home and away points for every target game, indexed by game_id. `targets` needs game_id, season, home_team, away_team, neutral_site,
    cutoff_utc. A target with no available observation gets NaN (never zero)."""
    if spec.kind != "offdef" or spec.recipe != "points":
        raise ValueError("expected_points_table needs an offdef/points specification")
    n = len(tidx)
    hi = targets["home_team"].map(tidx).to_numpy("int64")
    ai = targets["away_team"].map(tidx).to_numpy("int64")
    neutral = targets["neutral_site"].fillna(False).astype(bool).to_numpy()
    season = targets["season"].astype("int64").to_numpy()
    cut = to_ns(targets["cutoff_utc"])
    nt = len(targets)
    cols = {c: np.full(nt, np.nan) for c in ("mu", "eta", "o_home", "d_home", "o_away", "d_away", "n_home", "n_away", "fit_max_avail_ns")}
    for kav, rows in ratings.group_targets(obs, targets):
        if kav == 0:
            continue
        ref = int(cut[rows].min())
        s0 = int(season[rows].min())
        sl = slice(0, kav)
        w = ratings._decay_weights(obs, sl, spec, ref, s0)
        keep = w > 0
        if not keep.any():
            continue
        f = ratings.fit_offdef(obs.a[sl][keep], obs.b[sl][keep], obs.h[sl][keep], obs.y[sl][keep], w[keep], n, spec.lam)
        cols["fit_max_avail_ns"][rows] = float(obs.avail_ns[sl][keep].max())      # MEASURED: the latest availability time of any result the fit used
        cols["mu"][rows], cols["eta"][rows] = f["mu"], f["eta"]
        cols["o_home"][rows], cols["d_home"][rows] = f["o"][hi[rows]], f["d"][hi[rows]]
        cols["o_away"][rows], cols["d_away"][rows] = f["o"][ai[rows]], f["d"][ai[rows]]
        cols["n_home"][rows], cols["n_away"][rows] = f["n_off"][hi[rows]], f["n_off"][ai[rows]]
    eta = np.where(neutral, 0.0, cols["eta"])
    cols["eta"] = eta                                                   # the EFFECTIVE home edge (zero at a neutral site), so no consumer can misread the column
    home = cols["mu"] + eta + cols["o_home"] + cols["d_away"]
    away = cols["mu"] - eta + cols["o_away"] + cols["d_home"]
    out = pd.DataFrame({**cols, "home_pts": home, "away_pts": away, "total": home + away, "margin": home - away},
                       index=targets["game_id"].to_numpy())
    return out[list(COLUMNS)]


def t1_table(ctx: BuildContext, spec: RatingSpec, tidx: dict[str, int] | None = None, obs: Obs | None = None) -> pd.DataFrame:
    """Convenience: expected points for every target of a build context (observations built once unless supplied)."""
    tidx = tidx or ratings.team_index(ctx.targets)
    obs = obs if obs is not None else points_observations(ctx, tidx)
    ratings.assert_fit_uses_only_available(obs, ctx.targets)
    return expected_points_table(obs, spec, ctx.targets, tidx)
