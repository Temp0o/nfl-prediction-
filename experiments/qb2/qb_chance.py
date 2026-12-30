"""How sure to be of the depth chart's quarterback when he is not the one who started the last game.

F9's starter chances were learned for "the same quarterback as last game" (about 90%). When the depth chart names somebody else that is too high.
Registered in docs/research/PREREG_STARTER_CHANCE_2026-12-30.md before it was run. Learned only from who started in completed earlier seasons, never
from results, and never from the target game's own starter. NOT ADOPTED: it failed its registered check (starter_chance.json: better on average, but the lower bound is below zero). No model uses it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nflpred.data.asof import LeakageError
from nflpred.features import qb
from nflpred.features.pit import BuildContext
from nflpred.features.qb_chart import apply_override, chart_quarterbacks

OUTCOMES = ("chart", "last", "other")


def override_and_correct(ctx: BuildContext, depth_rows: pd.DataFrame) -> pd.DataFrame:
    """Apply the depth-chart override, then correct the chance on every side where chart and last game disagree. Returns those sides with both sets of chances."""
    before = qb.starter_state(ctx)[["game_id", "side", "c1", "category"]].rename(columns={"c1": "last", "category": "last_category"})
    apply_override(ctx, depth_rows)
    st = qb.starter_state(ctx).merge(before, on=["game_id", "side"], validate="1:1").merge(chart_quarterbacks(depth_rows)[["game_id", "team", "chart_known_at"]], on=["game_id", "team"], how="left", validate="m:1")
    d = st[st["chart_known_at"].notna() & st["last"].notna() & (st["c1"] != st["last"]) & ~st["opener"].astype(bool) & (st["last_category"] != "out_doubtful")].copy()
    q = ctx.qb_game
    played = ctx.history[["game_id", "stats_available_at"]].rename(columns={"stats_available_at": "label_known_at"})
    actual = q[q["started"].fillna(False).astype(bool)][["game_id", "team", "qb_id"]].merge(played, on="game_id", validate="m:1")
    d = d.merge(actual, on=["game_id", "team"], how="left", validate="1:1")
    d["outcome"] = [None if pd.isna(who) else "chart" if who == a else "last" if who == b else "other" for who, a, b in zip(d["qb_id"], d["c1"], d["last"])]

    pr = qb.starter_probabilities(ctx).set_index(["game_id", "side"])
    key = pd.MultiIndex.from_frame(d[["game_id", "side"]])
    p1, r = pr["p_c1"].reindex(key).to_numpy(float), pr["r_c2"].reindex(key).to_numpy(float)
    old = np.column_stack([p1, (1 - p1) * r, (1 - p1) * (1 - r)])
    new = old.copy()
    first = ctx.targets.groupby("season")["cutoff_utc"].min()
    for s in sorted(d["season"].unique()):
        past = d[(d["season"] < s) & d["outcome"].notna()]
        if past.empty:
            continue                                                                 # the first season with charts keeps the old chance
        if (past["label_known_at"] >= first[s]).any():
            raise LeakageError(f"a starter used to learn the chances for {s} was not yet known at that season's first cutoff")
        n = past["outcome"].value_counts().reindex(OUTCOMES, fill_value=0).to_numpy(float) + 1.0
        new[(d["season"] == s).to_numpy()] = n / n.sum()
    pr.loc[key, "p_c1"], pr.loc[key, "r_c2"] = new[:, 0], new[:, 1] / (new[:, 1] + new[:, 2])
    ctx.scratch["starter_probs"] = pr.reset_index()
    for i, o in enumerate(OUTCOMES):
        d[f"old_{o}"], d[f"new_{o}"] = old[:, i], new[:, i]
    return d.reset_index(drop=True)
