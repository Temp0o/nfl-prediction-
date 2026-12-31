"""Round 7, the TAUGHT model: weights learned from the closing point spread instead of from game results. Rules: docs/research/PREREG_ROUND7_taught.md.

MARKET-INFORMED BY TRAINING. At prediction time the model reads football facts only; the spreads of EARLIER seasons decided how much each fact counts.

    PYTHONPATH=. python experiments/phase3/round7/taught.py --training      # seasons 1999-2008 only: the figures quoted in the rules
    PYTHONPATH=. python experiments/phase3/round7/taught.py --rehearse      # 2009-2021 with invented lines and shuffled results: checks the code, shows nothing about any model
    PYTHONPATH=. python experiments/phase3/round7/taught.py                 # the one real run
"""
from __future__ import annotations

import json
import sys
import uuid
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.schema import read_table, table_path
from nflpred.data.settings import load_data_cfg
from nflpred.data.tables.dims import MARKET_LINES
from nflpred.evaluation import market as MK
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation.bootstrap import bootstrap_means, mean_ci
from nflpred.evaluation.calibration import calibration_slope_intercept
from nflpred.evaluation.metrics import brier_per_game, expected_calibration_error, logloss_per_game
from nflpred.evaluation.multiplicity import analyze_family
from nflpred.evaluation.straight_up import clopper_pearson
from nflpred.features import labels, pit, qb
from nflpred.features import round4 as R4
from nflpred.features import round6 as R6
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.features.context import context_extra_features
from nflpred.features.injury_burden import ALLOWED_BASIS, STATUS_WEIGHT
from nflpred.features.qb_change import qb_change
from nflpred.features.ratings import RatingSpec, all_frozen_specs, frozen_specs, margin_observations, offdef_observations, ratings_table, team_index
from nflpred.models import qb2
from nflpred.phase3_config import load_phase3_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ID = "R7_taught_2009_2021"
LAST_TRAINING, LAST = 2008, 2021
SCORED = range(2009, 2022)
FIRST_ROW, FIRST_OOS = 2000, 2001           # lines of 1999 are not used (no quarterback values yet, ratings still empty); 2001 is the first season forecast from earlier ones
ALPHA = 300.0                               # ridge penalty, chosen on 1999-2008 by the error against the spread, never by game results
HOME_HALF_LIFE = 4.0                        # seasons; the same as N1h's own home-field correction
SIGMA = 13.86                               # published spread-to-win constant, used only where a moneyline is missing (as in round 6)
WEIGHT_FROM, WEIGHT_PRIOR_SD = 2006, 0.2    # second opinion: moneylines begin in 2006; the weight starts from "the line is right"
N_BOOT, SEED = 4000, 20261231
PRIMARY = "taught_average"
SECONDARY = {"taught": ("N1h", 9), "second_opinion": ("market", 9)}
GROUP_OF = {"OL": "ol", "DL": "front", "LB": "front", "DB": "db", "WR": "rec", "TE": "rec", "RB": "rb"}   # special teams, unknown positions and quarterbacks are left out


# ------------------------------------------------------------------ facts
def _rating(ctx, spec: RatingSpec) -> pd.DataFrame:
    """Home minus away, home field left out (every column of the wide table that is a strength is a plain difference, so the constant is the home field)."""
    tidx = team_index(ctx.targets)
    obs = margin_observations(ctx, tidx) if spec.kind == "margin" else offdef_observations(ctx, spec.recipe, spec.tier, tidx)
    r = ratings_table(obs, spec, ctx.targets, tidx)
    n = spec.name
    if spec.kind == "margin":
        return pd.DataFrame({f"{n}_r": r[f"{n}_r_home"] - r[f"{n}_r_away"], f"{n}_hfa": r[f"{n}_hfa"]})
    return pd.DataFrame({f"{n}_off": r[f"{n}_o_home"] - r[f"{n}_o_away"], f"{n}_def": r[f"{n}_d_away"] - r[f"{n}_d_home"]})


def ratings(ctx) -> pd.DataFrame:
    base, der = frozen_specs(ctx.p2), all_frozen_specs(ctx.p2)
    pa, ru, sm = base["pass_epa"], base["rush_epa"], base["score_margin"]
    specs = [replace(sm, name="mg_fast", half_life_days=60.0), replace(sm, name="mg_slow", half_life_days=730.0),
             replace(sm, name="mg_now", half_life_days=1e5, max_seasons_back=0),                       # this season only; nothing in week 1
             RatingSpec("pts", "offdef", "points", "score", sm.half_life_days, 1.0, 2.0),
             pa, ru, replace(pa, name="pass_slow", half_life_days=730.0), replace(pa, name="pass_now", half_life_days=1e5, max_seasons_back=0),
             replace(pa, name="pass_success", recipe="pass_success"), replace(ru, name="rush_success", recipe="rush_success"),
             replace(pa, name="pass_epa_comp", recipe="pass_epa_comp")]
    specs += [der[k] for k in ("pass_epa_early", "pass_explosive", "rush_explosive", "sack_rate", "turnover_rate", "penalty_rate")]
    out = pd.concat([_rating(ctx, s) for s in specs], axis=1)
    return out.drop(columns=["mg_fast_hfa", "mg_now_hfa"])


def record(ctx) -> pd.DataFrame:
    """Win share this season and last season (each shrunk towards one half by four games), and the margin of the last game: home minus away."""
    past = R4._team_past(ctx)
    past = past.assign(win=(past["margin"] > 0) + 0.5 * (past["margin"] == 0))
    out = {}
    for side in ("home", "away"):
        tt = R4._side_targets(ctx, side)
        cs, r = pit.available_prefix(past, tt, "team")
        ts, seas, win, mar = ctx.targets["season"].astype(int).to_numpy(), cs["season"].to_numpy(int), cs["win"].to_numpy(float), cs["margin"].to_numpy(float)
        now, prev, last = np.zeros(len(tt)), np.zeros(len(tt)), np.zeros(len(tt))
        for i, (s, na) in enumerate(zip(r["start"].to_numpy(), r["n_avail"].to_numpy())):
            k = np.arange(s, s + na)
            a, b = win[k[seas[k] == ts[i]]], win[k[seas[k] == ts[i] - 1]]
            now[i], prev[i] = (a.sum() + 2) / (len(a) + 4) - 0.5, (b.sum() + 2) / (len(b) + 4) - 0.5
            last[i] = np.clip(mar[s + na - 1], -28, 28) if len(a) else 0.0
        out[side] = pd.DataFrame({"wins_now": now, "wins_prev": prev, "last_margin": last}, index=tt["game_id"].to_numpy())
    return out["home"] - out["away"]


def injuries_by_group(ctx) -> pd.DataFrame:
    """Status-weighted players lost by position group, away minus home (positive = the away side is hurt more). Exists from 2010. A side without a usable report is UNKNOWN: the
    difference is then missing, and the model reads it as "no difference known", never as healthy."""
    status, rows = ctx.injuries
    ok = status.loc[status["availability"] == "available", ["game_id", "team"]].drop_duplicates()
    r = rows.drop(columns=["cutoff_utc"], errors="ignore").merge(ok, on=["game_id", "team"]).merge(ctx.targets[["game_id", "cutoff_utc"]], on="game_id", validate="m:1")
    r = r[r["known_at"].notna() & r["known_at_basis"].isin(ALLOWED_BASIS) & (r["known_at"] < r["cutoff_utc"])]
    r = r.sort_values(["game_id", "team", "gsis_id", "known_at"], kind="stable").drop_duplicates(["game_id", "team", "gsis_id"], keep="last")
    r = r.assign(w=r["report_status"].astype("string").str.strip().str.upper().map(STATUS_WEIGHT).fillna(0.0).astype(float), g=r["position_group"].astype("string").map(GROUP_OF))
    have = pd.MultiIndex.from_frame(r[["game_id", "team"]].drop_duplicates())
    lost = r[r["g"].notna()].pivot_table(index=["game_id", "team"], columns="g", values="w", aggfunc="sum", fill_value=0.0).reindex(have).fillna(0.0)
    t = ctx.targets
    side = {s: lost.reindex(pd.MultiIndex.from_arrays([t["game_id"], t[f"{s}_team"]])).to_numpy(float) for s in ("home", "away")}
    return pd.DataFrame(side["away"] - side["home"], columns=[f"inj_{c}" for c in lost.columns], index=t["game_id"].to_numpy())


def stakes(ctx, teams: pd.DataFrame) -> pd.DataFrame:
    """Late-season standings, from results known at the cutoff and the schedule: home minus away for `locked` (in the playoffs, and neither the first seed nor a bye can still change:
    such teams often rest their starters) and `out` (cannot reach the playoffs). Tie-breaks are not computed: an equal number of wins counts as undecided, so both flags miss some
    cases and are never set too early. Regular season from 2002, when the present divisions began; 0 elsewhere."""
    div, conf = teams.set_index("team")["division"].to_dict(), teams.set_index("team")["conference"].to_dict()
    t = ctx.targets.reset_index(drop=True)
    h = ctx.history[(ctx.history["game_type"] == "REG")]
    known, hw = pit.to_ns(h["score_available_at"]), np.where(h["home_score"] > h["away_score"], 1.0, np.where(h["home_score"] == h["away_score"], 0.5, 0.0))
    reg = t[(t["game_type"] == "REG") & (t["season"].astype(int) >= 2002)]
    cut = pit.to_ns(t["cutoff_utc"])
    out = np.zeros((len(t), 2))
    for season, g in reg.groupby(reg["season"].astype(int)):
        names = sorted(set(g["home_team"]) | set(g["away_team"]))
        ix = {n: i for i, n in enumerate(names)}
        total = np.bincount(np.r_[g["home_team"].map(ix), g["away_team"].map(ix)].astype(int), minlength=len(names)).astype(float)
        dv, cf = np.array([f"{conf[n]} {div[n]}" for n in names]), np.array([conf[n] for n in names])
        seeds, bye = (7, 1) if season >= 2020 else (6, 2)
        m = h["season"].astype(int).to_numpy() == season
        a, b, k, w = h["home_team"][m].map(ix).to_numpy(int), h["away_team"][m].map(ix).to_numpy(int), known[m], hw[m]
        for c in np.unique(cut[g.index]):
            rows = g.index[cut[g.index] == c]
            on = k < c
            W = np.bincount(a[on], w[on], len(names)) + np.bincount(b[on], 1 - w[on], len(names))
            left = total - np.bincount(a[on], minlength=len(names)) - np.bincount(b[on], minlength=len(names))
            if left.min() > 4:
                continue
            top = W + left
            flag = np.zeros((len(names), 2))
            for i in range(len(names)):
                riv, con = (dv == dv[i]), (cf == cf[i])
                riv[i] = con[i] = False
                lead = {d: max((W[j], -j, j) for j in np.flatnonzero(dv == d))[2] for d in set(dv[cf == cf[i]])}     # the present leader of each division of the conference
                others = np.array([j for d, j in lead.items() if d != dv[i]])
                if W[i] > top[riv].max():                                          # division won: is a bye or the first seed still open?
                    flag[i, 0] = all((top[others] >= W[i]).sum() < s or (W[others] > top[i]).sum() >= s for s in (1, bye))
                elif W[riv].max() > top[i]:                                        # division lost: wild card or nothing
                    rest = np.array([j for j in np.flatnonzero(con) if j not in lead.values()], dtype=int)
                    flag[i, 1] = (W[rest] > top[i]).sum() >= seeds - 4
                    flag[i, 0] = (top[rest] >= W[i]).sum() < seeds - 4
            hi, ai = t.loc[rows, "home_team"].map(ix).to_numpy(int), t.loc[rows, "away_team"].map(ix).to_numpy(int)
            out[rows] = flag[hi] - flag[ai]
    return pd.DataFrame(out, columns=["locked_diff", "out_diff"], index=t["game_id"].to_numpy())


def table(cfg, p2, last: int = LAST) -> pd.DataFrame:
    """One row per scheduled game through `last`: the nine facts of N1h and the wide set. No result of the game itself, no betting line."""
    pg = PregameData(cfg, load_data_cfg(cfg))
    dg = pg.table("dim_game")
    dg = dg[dg["season"].astype(int) <= last]
    keep = lambda t: t[t["game_id"].isin(dg["game_id"])]  # noqa: E731
    st, rows = pg.injuries_asof("final")
    ctx = pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, team_game=keep(pg.table("team_game")), qb_game=keep(pg.table("qb_game")), injuries=(keep(st), keep(rows)))
    f = qb2.build_frame(ctx, None).set_index("game_id")
    raw = ROOT / "data" / "v1" / "raw" / "pbp"
    files = [raw / f"play_by_play_{s}.csv.gz" for s in range(1999, last + 1)]
    extra = pd.concat([R4.extra_team_game(p) for p in files], ignore_index=True)
    unc = qb.qb_uncertainty(ctx)
    parts = [ratings(ctx), record(ctx), injuries_by_group(ctx), R4.travel(ctx), R4.coaching(ctx), R4.venue_split(ctx), R4.qb_experience(ctx), context_extra_features(ctx),
             pd.DataFrame({"qb_sure_diff": unc["qb_p_prior_home"] - unc["qb_p_prior_away"]}),
             R4.form(ctx, 3), R4.form(ctx, 10), stakes(ctx, pg.table("dim_team"))]
    parts += [R4.rate_rating(ctx, extra, n) for n in ("late_down", "red_zone")] + [R4.special_teams(ctx, extra)]
    pick = json.loads((ROOT / "experiments" / "phase3" / "round6" / "qb_screen.json").read_text())["chosen"]      # settings chosen on 1999-2008 in round 6
    spec = R6.QBSpec(pick["runs"], pick["opponent"], pick["half_life"], pick["prior"], pick["draft"])
    runs = pd.concat([R6.quarterback_runs(p) for p in files], ignore_index=True)
    with R6.second_version(ctx, R6.events(ctx, runs, spec), spec, R6.draft_x(pg.table("dim_player")), pick["draft_slope"], pick["draft_centre"]):
        parts.append(pd.DataFrame({"v2_exp": qb.qb_expected_value(ctx)["qb_exp_value_diff"], "v2_change": qb_change(ctx)["qb_change_diff"]}))
    parts.append(R6.snap_injuries(ctx, keep(pg.table("player_game_snaps"))))
    f = pd.concat([f, *parts], axis=1, verify_integrity=True)
    assert len(f) == len(dg)
    return f.reset_index(names="game_id")


# ------------------------------------------------------------------ the wide set of facts the learner sees
def wide(f: pd.DataFrame) -> pd.DataFrame:
    """Plain differences (home minus away), plus the same strengths early in the season and in the playoffs, where they count differently. Nothing here is fitted."""
    early = np.exp(-(f["home_games_before"] + f["away_games_before"]) / 2 / 4)
    strength = {"elo": f["elo_home"] - f["elo_away"], "margin": f["score_margin_r_home"] - f["score_margin_r_away"], "margin_slow": f["mg_slow_r"], "margin_now": f["mg_now_r"], "wins_now": f["wins_now"]}
    more = {k: f[k] for k in ("qb_exp_value_diff", "v2_exp", "wins_prev", "pass_epa_off", "pass_epa_def")}
    x = {c: f[c] for c in f.columns if c.endswith(("_off", "_def"))}
    x |= {c: f[c] for c in ("mg_fast_r", "late_down_edge", "red_zone_edge", "special_edge", "qb_change_diff", "v2_change", "qb_experience_diff", "qb_sure_diff", "last_margin", "form3_resid", "form3_epa",
                            "form10_resid", "form10_epa", "rest_diff", "neutral_site", "is_playoff", "div_game", "indoor_prior", "travel_away_kmi", "travel_home_kmi", "tz_shift_away", "early_body_clock_away",
                            "away_second_straight_road", "coach_tenure_diff", "split_home", "split_away", "mg_slow_hfa", "primetime", "locked_diff", "out_diff")}
    x |= {"bye_diff": f["home_bye"] - f["away_bye"], "short_diff": f["home_short_week"] - f["away_short_week"], "coach_debut_diff": f["coach_debut_home"] - f["coach_debut_away"],
          "home_early": (1 - f["neutral_site"]) * early}
    x |= strength | more | {f"{k}_early": v * early for k, v in (strength | more).items()} | {f"{k}_playoff": strength[k] * f["is_playoff"] for k in ("elo", "margin", "margin_slow", "wins_now")}
    x |= {c: f[c].fillna(0.0) for c in f.columns if c.startswith("inj_") or c in ("snaps_lost_off_diff", "snaps_lost_def_diff")}      # unknown = no difference known
    return pd.DataFrame(x).astype("float64")


# ------------------------------------------------------------------ the learner
def fit_predict(X: pd.DataFrame, spread: pd.Series, home: np.ndarray, season: np.ndarray, target: int, alpha: float = ALPHA) -> np.ndarray:
    """Ridge regression of the closing spread on the facts, on seasons FIRST_ROW..target-1; the forecast spread of the target season's games."""
    a, b = (season >= FIRST_ROW) & (season < target) & spread.notna().to_numpy(), season == target
    A = X[a]
    med = A.median()
    A, B, y = A.fillna(med).to_numpy(), X[b].fillna(med).to_numpy(), spread[a].to_numpy(float)
    mu, sd = A.mean(axis=0), A.std(axis=0)
    ok = np.isfinite(sd) & (sd > 1e-9)                                         # a fact that does not exist yet (injuries before 2010) is left out of the fit
    A, B, m = (A[:, ok] - mu[ok]) / sd[ok], (B[:, ok] - mu[ok]) / sd[ok], y.mean()
    beta = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (y - m))
    w = home[a] * 2.0 ** (-(target - 1 - season[a]) / HOME_HALF_LIFE)          # the home field of recent seasons counts more, as in N1h
    shift = float((w * (y - m - A @ beta)).sum() / w.sum())
    return B @ beta + m + shift * home[b]


def one_scale(z: np.ndarray, y: np.ndarray) -> float:
    """logit(home win) = scale x forecast spread, by least log loss."""
    b = 0.12
    for _ in range(100):
        p = expit(b * z)
        step = ((y - p) * z).sum() / (p * (1 - p) * z * z).sum()
        b += step
        if abs(step) < 1e-12:
            return float(b)
    raise ValueError("the scale did not converge")


def one_weight(base, step, y) -> float:
    """logit = line + w (taught - line), 0 <= w <= 1, by log loss plus the prior that the line is right."""
    grid = np.linspace(0, 1, 201)
    z = base[None, :] + grid[:, None] * step[None, :]
    return float(grid[np.argmin((np.logaddexp(0, z) - z * y[None, :]).sum(axis=1) + grid ** 2 / (2 * WEIGHT_PRIOR_SD ** 2))])


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def market_prob(L: pd.DataFrame) -> np.ndarray:
    """Round 6's reference: the two moneylines without the bookmaker's margin; the spread through a normal curve where one is missing."""
    money = MK.devig_home_win(L["home_moneyline"].to_numpy(float), L["away_moneyline"].to_numpy(float))
    return np.where(np.isfinite(money), money, norm.cdf(L["spread_line"].to_numpy(float) / SIGMA))


def predict(f: pd.DataFrame, L: pd.DataFrame, scored) -> tuple[pd.DataFrame, dict]:
    """`f` holds labelled games, `L` their lines. Every season is forecast from earlier seasons only: facts, lines and results alike."""
    f = f.merge(L[["game_id", "spread_line", "home_moneyline", "away_moneyline"]], on="game_id", how="left", validate="1:1")
    season, home = f["season"].to_numpy(int), 1.0 - f["neutral_site"].to_numpy(float)
    X, spread = wide(f), f["spread_line"].astype("float64")
    f["taught_spread"] = np.nan
    for s in range(FIRST_OOS, max(scored) + 1):
        f.loc[season == s, "taught_spread"] = fit_predict(X, spread, home, season, s)
    f["market"] = market_prob(f)
    d = f[(f["tie"] == 0) & (season >= FIRST_OOS)].reset_index(drop=True)
    season, y, z = d["season"].to_numpy(int), d["home_win"].to_numpy(float), d["taught_spread"].to_numpy(float)
    d["taught"], d["N1h"], d["second_opinion"], info = np.nan, np.nan, np.nan, {}
    for s in range(FIRST_OOS + 2, max(scored) + 1):                            # the scale needs forecasts made in earlier seasons, not fitted values
        old, now = season < s, season == s
        info[s] = {"points_to_logit": one_scale(z[old], y[old])}
        d.loc[now, "taught"] = expit(info[s]["points_to_logit"] * z[now])
    m, t = logit(d["market"]), logit(d["taught"])
    for s in scored:
        now, old = season == s, (season >= WEIGHT_FROM) & (season < s) & np.isfinite(m)
        d.loc[now, "N1h"] = qb2.fit(f[f["season"] < s], s, offset=True).predict(d[now]).to_numpy()
        info[s]["weight_of_taught_beside_the_line"] = w = one_weight(m[old], (t - m)[old], y[old]) if old.any() else 0.0
        d.loc[now, "second_opinion"] = expit(m[now] + w * (t - m)[now])
    d = d[d["season"].isin(list(scored))]
    d["taught_average"] = expit((logit(d["taught"]) + logit(d["N1h"])) / 2)
    print("games", len(d), "without any line", int(d["market"].isna().sum()), "error against the spread, points:",
          {int(s): round(float(np.sqrt(((g["taught_spread"] - g["spread_line"].astype(float)) ** 2).mean())), 2) for s, g in d.groupby("season")})
    d = d[d["market"].notna()].rename(columns={"home_win": "y"})
    d["spread_line"] = d["spread_line"].astype("float64")
    return d[["game_id", "season", "week", "y", "N1h", "taught_spread", "taught", "taught_average", "market", "second_opinion", "spread_line"]].sort_values(["season", "week", "game_id"], kind="stable").reset_index(drop=True), info


# ------------------------------------------------------------------ the verdict
def report(P: pd.DataFrame, need: int) -> dict:
    y, season = P["y"].to_numpy(), P["season"].to_numpy()
    g = np.array([f"{a}-{b}" for a, b in zip(season, P["week"])])
    names = ["N1h", PRIMARY, *SECONDARY, "market"]
    ll = {k: logloss_per_game(y, P[k].to_numpy(float)) for k in names}
    right = {k: ((P[k].to_numpy(float) > 0.5) == (y == 1)).astype(float) for k in names}
    ref = {PRIMARY: "N1h"} | {k: r for k, (r, _) in SECONDARY.items()}
    fam = analyze_family({k: ll[k] - ll[ref[k]] for k in SECONDARY}, g, n_boot=N_BOOT, seed=SEED).to_frame()
    out = {"primary": PRIMARY, "models": {}, "adopted": []}
    for k in names:
        p, n, hit = P[k].to_numpy(float), len(y), int(right[k].sum())
        b = {"games": n, "accuracy": hit / n, "ci95": list(clopper_pearson(hit, n, 0.025, 0.025)), "logloss": float(ll[k].mean()), "brier": float(brier_per_game(y, p).mean()),
             "calibration": calibration_slope_intercept(y, p), "ece": float(expected_calibration_error(y, p))}
        b["periods"] = {a: {"accuracy": float(right[k][m].mean()), "logloss": float(ll[k][m].mean()), "games": int(m.sum())} for a, m in (("to 2015", season <= 2015), ("2016-2021", season >= 2016)) if m.any()}
        if k in ref:
            d = ll[k] - ll[ref[k]]
            per = {int(s): float(d[season == s].mean()) for s in np.unique(season)}
            better = sum(v < -1e-7 for v in per.values())                      # an unchanged season is not a better one
            sim = float(fam.loc[k, "ci_sim_high"]) if k in SECONDARY else float(np.quantile(bootstrap_means(d, g, N_BOOT, SEED), 0.95))
            b |= {"reference": ref[k], "minus_reference": mean_ci(d, g, n_boot=N_BOOT, level=0.95, seed=SEED), "accuracy_minus_reference": mean_ci(right[k] - right[ref[k]], g, n_boot=N_BOOT, level=0.95, seed=SEED),
                  "minus_market": mean_ci(ll[k] - ll["market"], g, n_boot=N_BOOT, level=0.95, seed=SEED), "per_season": per, "seasons_better": better, "upper_bound_for_the_rule": sim,
                  "meets_the_rule": bool(sim < 0 and better >= need)}
            if b["meets_the_rule"]:
                out["adopted"].append(k)
        out["models"][k] = b
    # Described, decides nothing: what the results say about "taught minus line" once the line is in the formula (0 = the taught model knows nothing the line does not).
    m, t = logit(P["market"]), logit(P["taught"])
    Z = np.column_stack([m, t - m])
    c = LogisticRegression(C=1e6).fit(Z, y).coef_[0]
    rng, boot = np.random.default_rng(SEED), []
    where = [np.flatnonzero(g == w) for w in np.unique(g)]
    for _ in range(400):
        i = np.concatenate([where[j] for j in rng.integers(0, len(where), len(where))])
        boot.append(LogisticRegression(C=1e6).fit(Z[i], y[i]).coef_[0][1])
    out["taught_beside_the_line"] = {"factor_of_the_line": float(c[0]), "factor_of_taught_minus_line": float(c[1]), "ci95": [float(q) for q in np.quantile(boot, [0.025, 0.975])]}
    w = lambda a, b: float(np.sqrt(np.mean(P[a] * (1 - P[a]) * (logit(P[a]) - logit(P[b])) ** 2)))  # noqa: E731
    out["distance"] = {"N1h to taught": w("N1h", "taught"), "N1h to taught_average": w("N1h", "taught_average"), "market to taught": w("market", "taught")}
    return out


def show(r: dict) -> None:
    for k, b in r["models"].items():
        d = b.get("minus_reference")
        print(f"{k:15s} acc {b['accuracy']:.4f} ll {b['logloss']:.5f} brier {b['brier']:.5f} slope {b['calibration']['slope']:.2f} ece {b['ece']:.3f}"
              + (f"  minus {b['reference']} {d['value']:+.5f} ({d['ci_low']:+.5f}, {d['ci_high']:+.5f}) upper {b['upper_bound_for_the_rule']:+.5f} better {b['seasons_better']}/{len(b['per_season'])} {'ADOPT' if b['meets_the_rule'] else ''}"
                 f" acc {100 * b['accuracy_minus_reference']['value']:+.2f} ({100 * b['accuracy_minus_reference']['ci_low']:+.2f}, {100 * b['accuracy_minus_reference']['ci_high']:+.2f})" if d else "")
              + "  " + " ".join(f"{n}: {x['accuracy']:.4f}/{x['logloss']:.4f}" for n, x in b["periods"].items()))
    print("adopted:", r["adopted"], "| beside the line:", json.dumps(r["taught_beside_the_line"]), "| distance:", json.dumps(r["distance"]))


# ------------------------------------------------------------------ lines and the three modes
def training_lines(cfg) -> pd.DataFrame:
    """Lines of 1999-2008 only. The guarded reader has no token for these seasons, because they are never scored under a rule; 2009 and later come from the guarded reader alone."""
    L = read_table(table_path(load_data_cfg(cfg).market_dir, MARKET_LINES), MARKET_LINES)
    return L[L["season"].astype(int) <= LAST_TRAINING].reset_index(drop=True)


def invented(f: pd.DataFrame, L: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rehearsal: results of 2009-2021 shuffled within each season, lines of 2009-2021 made up from the model taught on 1999-2008 plus noise."""
    rng = np.random.default_rng(7)
    f = f.copy()
    for s, idx in f[f["season"] > LAST_TRAINING].groupby("season").groups.items():
        j = rng.permutation(np.asarray(idx))
        f.loc[idx, ["home_win", "margin", "tie"]] = f.loc[j, ["home_win", "margin", "tie"]].to_numpy()
    old = f.merge(L[["game_id", "spread_line"]], on="game_id", how="left")
    X, season, home = wide(old), old["season"].to_numpy(int), 1.0 - old["neutral_site"].to_numpy(float)
    new = season > LAST_TRAINING
    z = fit_predict(X, old["spread_line"].astype("float64"), home, np.where(new, LAST_TRAINING + 1, season), LAST_TRAINING + 1)
    line = np.round((z + rng.normal(0, 2.4, new.sum())) * 2) / 2
    q = np.clip(norm.cdf(line / SIGMA), 0.04, 0.96)
    price = lambda p: np.where(p > 0.5, -100 * p / (1 - p), 100 * (1 - p) / p)  # noqa: E731
    made = pd.DataFrame({"game_id": old.loc[new, "game_id"].to_numpy(), "spread_line": line, "home_moneyline": price(np.minimum(q * 1.03, 0.98)), "away_moneyline": price(np.minimum((1 - q) * 1.03, 0.98))})
    made.loc[:20, ["home_moneyline", "away_moneyline"]] = np.nan
    return f, pd.concat([L[made.columns].astype({c: "float64" for c in made.columns[1:]}), made], ignore_index=True)


def main(mode: str) -> None:
    cfg, p2, p3 = load_config(), load_phase2_config(), load_phase3_config()
    cache = ROOT / "tmp7" / "table.pkl"                                          # for the two practice modes only; the real run always builds its inputs itself
    if mode != "real" and cache.exists():
        f = pd.read_pickle(cache)
    else:
        f = table(cfg, p2)
        if mode != "real" and cache.parent.exists():
            f.to_pickle(cache)
    dg = PregameData(cfg, load_data_cfg(cfg)).table("dim_game")
    dg = dg[dg["season"].astype(int) <= (LAST_TRAINING if mode == "training" else LAST)]
    f = labels.attach_labels(f[f["season"].isin(dg["season"].astype(int))], dg)
    L = training_lines(cfg)
    if mode == "training":
        P, info = predict(f, L, range(FIRST_OOS + 2, LAST_TRAINING + 1))
        print("1999-2008, training seasons: settings were chosen here"), print({s: {k: round(v, 3) for k, v in x.items()} for s, x in info.items()})
        show(report(P, 5))
        return
    if mode == "rehearse":
        f, L = invented(f, L)
        P, info = predict(f, L, SCORED)
        assert np.isfinite(P[["N1h", PRIMARY, *SECONDARY, "market"]].to_numpy(float)).all() and len(P) == P["game_id"].nunique() and sorted(P["season"].unique()) == list(SCORED)
        print("REHEARSAL, invented lines and shuffled results: nothing below says anything about a model"), print({s: {k: round(v, 3) for k, v in x.items()} for s, x in info.items()})
        show(report(P, 9))
        return
    saved = pd.read_csv(ROOT / "experiments" / "phase3" / "round6" / "round6_per_game.csv.gz", usecols=["game_id", "N1h"]).set_index("game_id")["N1h"]
    check = f[(f["season"].isin([2009, 2021])) & (f["tie"] == 0)]
    again = pd.concat([qb2.fit(f[f["season"] < s], s, offset=True).predict(check[check["season"] == s]) for s in (2009, 2021)])
    gap = float((again - saved.reindex(again.index)).abs().max())
    print("largest difference to the saved 2009 and 2021 predictions of N1h:", gap)
    if not gap < 1e-6:
        raise SystemExit("VOID: the reference model does not reproduce its saved predictions; nothing was opened")
    why = "round 7 (docs/research/PREREG_ROUND7_taught.md): weights taught by the closing spread, one primary and two secondary variants, development seasons 2009-2021"
    confirm = S.authorize(cfg, p2, p3, "confirm", comparison=ID, reason=why)       # first: this one needs a fully committed window log
    tune = S.authorize(cfg, p2, p3, "tune", reason=why)
    assert sorted([*tune.seasons, *confirm.seasons]) == list(SCORED)
    cols = ["game_id", "season", "spread_line", "home_moneyline", "away_moneyline"]
    P, info = predict(f, pd.concat([L[cols], MK.load_market(cfg, tune)[cols], MK.load_market(cfg, confirm, comparison=ID)[cols]], ignore_index=True), SCORED)
    r = report(P, 9)
    run_id = uuid.uuid4().hex[:12]
    P.to_csv(HERE / "taught_per_game.csv.gz", index=False, float_format="%.8f")
    (HERE / "taught.json").write_text(json.dumps({"run_id": run_id, "label": "2009-2021, development seasons used before; 3 variants; MARKET-INFORMED BY TRAINING", "fitted": info, **r}, indent=1, default=float) + "\n")
    S.record_completed(cfg, p3, window="confirm", comparison=ID, run_id=run_id)
    show(r)


if __name__ == "__main__":
    main("rehearse" if "--rehearse" in sys.argv else "training" if "--training" in sys.argv else "real")
