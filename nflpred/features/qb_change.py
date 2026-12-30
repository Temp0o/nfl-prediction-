"""How far the quarterback expected to start differs from the quarterbacks who earned the team's rating.

A team rating built with one quarterback says little about the same team with another. F9 (`qb_expected_value`) measures how good the expected starter is;
this measures the CHANGE the rating has not absorbed yet. Found and tested in round 4 (docs/research/PREREG_ROUND4_2026-12-30.md) and used by the QB2 model.
Inputs are pregame only: the expected-starter distribution (never the actual starter of the game), and past games available before the cutoff.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import qb
from .pit import BuildContext, available_prefix, to_ns
from .ratings import DAY_NS, frozen_specs


def qb_change(ctx: BuildContext) -> pd.DataFrame:
    """The expected quarterback's value minus the value of the quarterbacks who started the games behind the team's rating (weights: F1's frozen decay).
    F9 says how good the expected starter is; this says how far he differs from what the rating already contains."""
    spec = frozen_specs(ctx.p2)["score_margin"]
    q = ctx.qb_game
    started = q[q["started"].fillna(False).astype(bool)][["game_id", "team", "qb_id"]]
    chain = started.merge(ctx.history[["game_id", "season", "kickoff_utc", "stats_available_at"]], on="game_id", how="inner", validate="m:1").rename(columns={"stats_available_at": "known_at"})
    mix = qb.expected_starter_mixture(ctx).set_index(["game_id", "side"])["e_value"]
    out = {}
    for side in ("home", "away"):
        t = ctx.targets
        tt = pd.DataFrame({"game_id": t["game_id"].to_numpy(), "team": t[f"{side}_team"].to_numpy(), "kickoff_utc": t["kickoff_utc"].to_numpy(),
                           "cutoff_utc": t["cutoff_utc"].to_numpy()})
        cs, r = available_prefix(chain, tt, "team")
        kick, tk, who, seas = to_ns(cs["kickoff_utc"]), to_ns(tt["kickoff_utc"]), cs["qb_id"].to_numpy(), cs["season"].to_numpy(int)
        ts = ctx.targets["season"].astype(int).to_numpy()
        row, ids, wts = [], [], []
        for i, (s, na) in enumerate(zip(r["start"].to_numpy(), r["n_avail"].to_numpy())):
            acc: dict = {}
            for j in range(s + na - 1, s - 1, -1):
                if ts[i] - seas[j] > spec.max_seasons_back:
                    break
                acc[who[j]] = acc.get(who[j], 0.0) + 2.0 ** (-(tk[i] - kick[j]) / DAY_NS / spec.half_life_days)
            for k, w in acc.items():
                row.append(i), ids.append(k), wts.append(w)
        v = qb.value_lookup(ctx, ids, tt["cutoff_utc"].iloc[row])["value"].to_numpy()
        row, wts = np.array(row, dtype=int), np.array(wts)
        ok = np.isfinite(v)
        num, den = np.bincount(row[ok], wts[ok] * v[ok], minlength=len(tt)), np.bincount(row[ok], wts[ok], minlength=len(tt))
        built = np.divide(num, den, out=np.full(len(tt), np.nan), where=den > 0)
        out[side] = mix.reindex(pd.MultiIndex.from_arrays([tt["game_id"], np.full(len(tt), side)])).to_numpy() - built
    return pd.DataFrame({"qb_change_diff": out["home"] - out["away"]}, index=ctx.targets["game_id"].to_numpy())
