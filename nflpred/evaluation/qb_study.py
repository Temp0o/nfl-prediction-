"""Step 6 gate: is the expected-starter model calibrated? Plus the explicitly marked oracle diagnostic.

The starter model (features/qb.py) says, for every team-game at a cutoff, how likely the carry-forward starter c1 is to start, how
likely the previous different starter c2 is to replace him, and how likely neither. This module scores those probabilities against
the actual starters, which are used here ONLY as labels (evaluation code may read labels; feature code may not).

GATE (declared before any result was looked at; evaluated on the final cutoff in the tune window and again in the confirm window):
  G1  log loss of P(c1 starts) is lower than that of the constant rate observed in earlier seasons;
  G2  calibration slope of y on logit(p) lies in [0.8, 1.25];
  G3  |mean predicted - observed rate| <= 0.01;
  G4  mixture coverage: |mean(p1 + p2) - observed share of games started by c1 or c2| <= 0.015.
The early cutoff, categories and seasons are reported, not gated. Nothing in the starter model is tuned (all constants are fixed and
documented in features/qb.py), so the confirm window is a check, not a second tuning set.

The oracle diagnostic replaces the expected starter's value by the value of the ACTUAL starter. It measures how much knowing the
starter would be worth and is never a model: its column is named `oracle_*`, the ladder refuses it unless `diagnostic_only`, and
its predictions are recorded under the name `DIAGNOSTIC-oracle:...`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..data.pregame import PregameData
from ..data.settings import load_data_cfg
from ..features import labels, pit, qb
from ..features.availability import PHASE1_RULE
from ..features.config import Phase2Cfg
from . import metrics as M
from .calibration import calibration_slope_intercept
from .phase2_splits import authorize_window

SLOPE_RANGE = (0.8, 1.25)
MEAN_TOL = 0.01
COVERAGE_TOL = 0.015
CUTOFFS = ("early", "final")


def load_qb_inputs(cfg: Config) -> tuple[pd.DataFrame, dict]:
    """(qb_game, {cutoff: injuries_asof(cutoff)}). The injuries are already limited to reports known strictly before each cutoff."""
    pg = PregameData(cfg, load_data_cfg(cfg))
    return pg.table("qb_game"), {c: pg.injuries_asof(c) for c in CUTOFFS}


def starter_sides(cfg: Config, p2: Phase2Cfg, dim_game: pd.DataFrame, qb_game: pd.DataFrame, injuries: dict, cutoff: str, *,
                  last_season: int) -> pd.DataFrame:
    """One row per (game, side) through `last_season`: the model's starter distribution and what actually happened."""
    dg = dim_game[dim_game["season"].astype("int64") <= last_season]
    keep = dg["game_id"]
    st, rows = injuries[cutoff]
    ctx = pit.make_context(dg, cutoff, p2, cfg.asof, PHASE1_RULE, qb_game=qb_game[qb_game["game_id"].isin(keep)],
                           injuries=(st[st["game_id"].isin(keep)], rows[rows["game_id"].isin(keep)]))
    state = qb.starter_state(ctx)
    mix = qb.expected_starter_mixture(ctx)
    prob = qb.starter_probabilities(ctx)
    out = state.merge(mix[["game_id", "side", "p1", "p2", "p3"]], on=["game_id", "side"], validate="1:1") \
               .merge(prob[["game_id", "side", "n_train"]], on=["game_id", "side"], validate="1:1")
    act = labels.actual_starters(qb_game[qb_game["game_id"].isin(keep)])                      # LABELS: never reach a feature
    out = out.merge(act, on=["game_id", "team"], how="left", validate="m:1")
    out["played"] = out["game_id"].isin(ctx.history["game_id"])
    out["y1"] = (out["actual_qb_id"] == out["c1"]).astype("float64")
    out["y12"] = ((out["actual_qb_id"] == out["c1"]) | (out["actual_qb_id"] == out["c2"])).astype("float64")
    out["cutoff"] = cutoff
    return out[out["played"] & out["actual_qb_id"].notna()].reset_index(drop=True)


def _usable(sides: pd.DataFrame) -> pd.DataFrame:
    """Rows where the model made a statement (a carry-forward starter exists and the table was trained)."""
    return sides[sides["c1"].notna() & sides["p1"].notna()]


def constant_rate_baseline(sides: pd.DataFrame) -> pd.Series:
    """For each row the share of earlier seasons' labelled sides in which c1 started (the no-feature benchmark)."""
    lab = sides[sides["c1"].notna()]
    by = lab.groupby("season")["y1"].agg(["sum", "count"]).sort_index()
    cs = by.cumsum().shift(1)
    rate = (cs["sum"] / cs["count"])
    return sides["season"].map(rate)


def gate(summary: dict) -> dict:
    if not summary.get("n"):
        return {"G1": False, "G2": False, "G3": False, "G4": False, "pass": False}
    g1 = summary["logloss_gain"] > 0
    g2 = SLOPE_RANGE[0] <= summary["slope"] <= SLOPE_RANGE[1]
    g3 = abs(summary["mean_p"] - summary["observed_rate"]) <= MEAN_TOL
    g4 = abs(summary["coverage_pred"] - summary["coverage_obs"]) <= COVERAGE_TOL
    return {"G1": bool(g1), "G2": bool(g2), "G3": bool(g3), "G4": bool(g4), "pass": bool(g1 and g2 and g3 and g4)}


def by_category(sides: pd.DataFrame) -> pd.DataFrame:
    u = _usable(sides)
    g = u.groupby("category")
    return pd.DataFrame({"n": g.size(), "mean_p1": g["p1"].mean(), "observed_c1_starts": g["y1"].mean(),
                         "mean_p1_plus_p2": g.apply(lambda d: (d["p1"] + d["p2"]).mean(), include_groups=False),
                         "observed_c1_or_c2": g["y12"].mean()}).reindex(list(qb.CATEGORIES)).dropna(how="all")


def reliability(sides: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    u = _usable(sides)
    cut = pd.cut(u["p1"], np.linspace(0.0, 1.0, bins + 1), include_lowest=True)
    g = u.groupby(cut, observed=True)
    return pd.DataFrame({"n": g.size(), "mean_p1": g["p1"].mean(), "observed": g["y1"].mean()})


def run_gate(cfg: Config, p2: Phase2Cfg, dim_game: pd.DataFrame, qb_game: pd.DataFrame, injuries: dict) -> dict:
    """Score the starter model on tune and confirm seasons at both cutoffs. Only the final cutoff is gated."""
    last = p2.window("confirm")[1]
    out: dict = {"windows": {}, "gate": {}}
    for window in ("tune", "confirm"):
        authorize_window(cfg, p2, window, f"Step 6 starter-probability calibration gate ({window})")
    for cutoff in CUTOFFS:
        sides = starter_sides(cfg, p2, dim_game, qb_game, injuries, cutoff, last_season=last)
        for window in ("tune", "confirm"):
            lo, hi = p2.window(window)
            sub = sides[(sides["season"] >= lo) & (sides["season"] <= hi)]
            # baseline is the running rate of ALL earlier seasons, so it is computed on the full history before restricting to the window
            full = sides
            rate = constant_rate_baseline(full)
            sub = sub.assign(_b=rate.reindex(sub.index))
            sm = summary(sub)
            out["windows"][(cutoff, window)] = {"summary": sm, "by_category": by_category(sub), "reliability": reliability(sub), "per_season": per_season(sub)}
            if cutoff == "final":
                out["gate"][window] = gate(sm)
    out["pass"] = all(g["pass"] for g in out["gate"].values())
    return out


def summary(sub: pd.DataFrame) -> dict:
    u = _usable(sub)
    u = u[u["_b"].notna()]
    if u.empty:
        return {"n": 0}
    y, p, b = u["y1"].to_numpy(), u["p1"].to_numpy(), u["_b"].to_numpy()
    ll, ll0 = float(M.logloss_per_game(y, p).mean()), float(M.logloss_per_game(y, b).mean())
    cal = calibration_slope_intercept(y, p)
    return {"n": int(len(u)), "observed_rate": float(y.mean()), "mean_p": float(p.mean()), "logloss": ll, "logloss_baseline": ll0,
            "logloss_gain": ll0 - ll, "brier": float(M.brier_per_game(y, p).mean()), "brier_baseline": float(M.brier_per_game(y, b).mean()),
            "slope": cal["slope"], "intercept": cal["intercept"], "coverage_pred": float((u["p1"] + u["p2"]).mean()), "coverage_obs": float(u["y12"].mean())}


def per_season(sub: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for s, d in sub.groupby("season"):
        sm = summary(d)
        if sm.get("n"):
            rows[int(s)] = {k: sm[k] for k in ("n", "observed_rate", "mean_p", "logloss_gain", "slope")}
    return pd.DataFrame(rows).T


def render_markdown(res: dict) -> str:
    def f(x, d=4):
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"
    L = ["# Step 6 gate: expected-starter probabilities", "",
         "Scores P(carry-forward starter c1 starts) and the mixture coverage against the ACTUAL starters (labels only). Gate (declared in advance, "
         f"final cutoff, tune and confirm): G1 log loss below the constant earlier-seasons rate; G2 calibration slope in {list(SLOPE_RANGE)}; "
         f"G3 |mean p - observed| <= {MEAN_TOL}; G4 |mean(p1+p2) - observed coverage| <= {COVERAGE_TOL}. The early cutoff is reported, not gated.", ""]
    for window in ("tune", "confirm"):
        g = res["gate"][window]
        L.append(f"**{window}, final cutoff: {'PASS' if g['pass'] else 'FAIL'}** (G1 {g['G1']}, G2 {g['G2']}, G3 {g['G3']}, G4 {g['G4']})")
    L += ["", f"**Gate overall: {'PASS' if res['pass'] else 'FAIL'}**", ""]
    for (cutoff, window), blk in res["windows"].items():
        s = blk["summary"]
        L += [f"## {cutoff} cutoff, {window} window", ""]
        if not s.get("n"):
            L += ["No usable rows.", ""]
            continue
        L += ["| n | observed c1 starts | mean p1 | log loss | baseline | gain | Brier | baseline Brier | slope | intercept | coverage pred | coverage obs |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|",
              f"| {s['n']} | {f(s['observed_rate'])} | {f(s['mean_p'])} | {f(s['logloss'])} | {f(s['logloss_baseline'])} | {f(s['logloss_gain'])} | "
              f"{f(s['brier'])} | {f(s['brier_baseline'])} | {f(s['slope'], 3)} | {f(s['intercept'], 3)} | {f(s['coverage_pred'])} | {f(s['coverage_obs'])} |", "",
              "By injury category of c1 (`unknown` = no usable report: never read as healthy)", "",
              "| category | n | mean p1 | observed c1 starts | mean p1+p2 | observed c1 or c2 |", "|---|---|---|---|---|---|"]
        for cat, r in blk["by_category"].iterrows():
            L.append(f"| {cat} | {int(r['n'])} | {f(r['mean_p1'])} | {f(r['observed_c1_starts'])} | {f(r['mean_p1_plus_p2'])} | {f(r['observed_c1_or_c2'])} |")
        L += ["", "Reliability of p1", "", "| p1 bin | n | mean p1 | observed |", "|---|---|---|---|"]
        for b, r in blk["reliability"].iterrows():
            L.append(f"| {b} | {int(r['n'])} | {f(r['mean_p1'])} | {f(r['observed'])} |")
        L += ["", "Per season", "", "| season | n | observed | mean p1 | log-loss gain | slope |", "|---|---|---|---|---|---|"]
        for s_, r in blk["per_season"].iterrows():
            L.append(f"| {s_} | {int(r['n'])} | {f(r['observed_rate'])} | {f(r['mean_p'])} | {f(r['logloss_gain'])} | {f(r['slope'], 3)} |")
        L.append("")
    return "\n".join(L)
