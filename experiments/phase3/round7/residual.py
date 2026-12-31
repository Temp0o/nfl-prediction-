"""Round 7, small corrections to the betting line (market-informed). Rules: docs/research/PREREG_ROUND7_residual.md, to be committed before the real run. Run once.

    PYTHONPATH=. python experiments/phase3/round7/residual.py --screen     # 1999-2008 only: are there situations in which the line is off? (2 minutes; add a number for fewer chance runs)
    PYTHONPATH=. python experiments/phase3/round7/residual.py --rehearse   # real inputs and lines, invented results from 2009 on; opens no window, writes nothing
    PYTHONPATH=. python experiments/phase3/round7/residual.py              # the real run, 2011-2021
The real run needs R7_residual_2011_2021 in the family list of config/phase3.toml, a named branch and a committed window log.
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.schema import read_table, table_path
from nflpred.data.settings import load_data_cfg
from nflpred.data.tables.dims import MARKET_LINES
from nflpred.evaluation import market as MK
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation.bootstrap import bootstrap_means
from nflpred.features import labels, pit
from nflpred.features import round4 as R4
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.models import qb2
from nflpred.phase3_config import load_phase3_config

MINE = Path(__file__).resolve().parent                                           # results of this round are written beside this file, not into round6
ROUND6 = MINE.parent / "round6"
sys.path.insert(0, str(ROUND6))
from round6 import N_BOOT, SEED, report, show  # noqa: E402

ID = "R7_residual_2011_2021"
REFERENCE, PRIMARY = "market", "two_corrections"
FIRST, LAST, NEED, FORWARD_FROM = 2011, 2021, 8, 2013                            # as in round 6
LINES = ["game_id", "spread_line", "total_line", "home_moneyline", "away_moneyline"]
SIGMA = 13.86                                                                    # as in round 6: published, not fitted
LAST_TRAINING = 2008                                                             # the own results of later games are blanked as soon as the table is built
FIRST_N1H = 2002                                                                 # the football model needs three seasons behind it
TAU = 0.03                                                                       # prior size of a correction, in logit per standard deviation of the situation: about a quarter of a point of spread

# The situations, their definitions and the direction expected, written down BEFORE any of them was compared with a result (0 = no direction claimed).
# Shift terms move the forecast toward one team and can change a pick. Scale terms multiply the line's own logit and can never change a pick.
SHIFT = {
    "home": 0,                 # home advantage priced wrongly: 1 unless the site is neutral
    "home_drift": -1,          # home advantage has been falling and the line follows late: home x (season - 2003.5) / 5
    "home_underdog": +1,       # home underdogs undervalued (Golec and Tamarkin 1991): 1 when the line favours the visitors
    "home_division": -1,       # familiar opponents make home advantage smaller: home x division game
    "home_late": +1,           # home advantage larger in December (weather): home x regular season from week 14
    "bye_diff": +1,            # rest of 13 or more days, regular season after week 1, home minus away
    "rest_diff": +1,           # difference in days of rest (at most 4) when neither team comes off a bye, regular season
    "travel": +1,              # thousands of miles travelled, away minus home
    "last_season": -1,         # weeks 1-4: last season's average margin, home minus away; the line leans on it too much
    "qb_change": 0,            # expected quarterback against those who earned the rating, home minus away
    "football_close": +1,      # the football model's logit minus the line's, only when the spread is 3 points or less
}
SCALE = {
    "total": -1,               # a point of spread is worth less when many points are expected: line x (total - 42) / 5
    "favourite": +1,           # favourites undervalued, more so the bigger they are: line x |line|
    "division_scale": -1,      # division games less predictable than the line says: line x division game
}
SITUATIONS = {**SHIFT, **SCALE}
# What is forecast on 2011-2021, decided after the screen: the two situations that held up, and all of them without choosing.
VARIANTS = {PRIMARY: ["travel", "last_season"], "all_corrections": list(SITUATIONS)}


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def logloss(y, z):
    """From the logit."""
    return np.logaddexp(0, z) - np.asarray(y, float) * z


# ------------------------------------------------------------------ inputs: results of 2009-2020 enter only as history for later games (Elo, ratings, last season's margin)
def build(cfg, p2, last: int = 2021) -> pd.DataFrame:
    """One row per game: what was known 90 minutes before kickoff. The game's own result is kept for 1999-2008 only and blanked at the end for later seasons."""
    pg = PregameData(cfg, load_data_cfg(cfg))
    dg = pg.table("dim_game")
    dg = dg[dg["season"].astype(int) <= last]
    keep = lambda t: t[t["game_id"].isin(dg["game_id"])]  # noqa: E731
    st, rows = pg.injuries_asof("final")
    ctx = pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, team_game=keep(pg.table("team_game")), qb_game=keep(pg.table("qb_game")), injuries=(keep(st), keep(rows)))
    f = labels.attach_labels(qb2.build_frame(ctx, None), dg)
    f["season"], f["week"] = f["season"].astype(int), f["week"].astype(int)
    f = f.merge(dg[["game_id", "home_team", "away_team", "home_rest", "away_rest"]], on="game_id", validate="1:1").merge(R4.travel(ctx).reset_index(names="game_id"), on="game_id", validate="1:1")
    f["last_margin_diff"] = _last_season(f)
    f = f[f["tie"] == 0].reset_index(drop=True)                                  # ties are left out everywhere in this project
    f.loc[f["season"] > LAST_TRAINING, ["home_win", "margin", "home_score", "away_score", "total"]] = np.nan
    return f


def _last_season(f: pd.DataFrame) -> np.ndarray:
    """Average regular-season margin of the season before, home minus away; missing for a team without one."""
    r = f[f["game_type"] == "REG"]
    long = pd.concat([pd.DataFrame({"season": r["season"], "team": r["home_team"], "m": r["margin"]}), pd.DataFrame({"season": r["season"], "team": r["away_team"], "m": -r["margin"]})])
    avg = long.groupby(["season", "team"])["m"].mean().to_dict()
    get = lambda side: np.array([avg.get((s - 1, t), np.nan) for s, t in zip(f["season"], f[f"{side}_team"])], float)  # noqa: E731
    return get("home") - get("away")


def direct_lines(cfg, last: int) -> pd.DataFrame:
    """Lines only, no results. The guarded reader covers scored seasons only, so the training seasons (and the rehearsal, which scores nothing real) are read directly."""
    m = read_table(table_path(load_data_cfg(cfg).market_dir, MARKET_LINES), MARKET_LINES)
    return m[m["season"].astype(int) <= last][LINES].reset_index(drop=True)


def market(x: pd.DataFrame) -> np.ndarray:
    """The reference of round 6: moneylines without the bookmaker's margin, the spread where a moneyline is missing."""
    h, a = MK.american_to_prob(x["home_moneyline"]), MK.american_to_prob(x["away_moneyline"])
    money = h / (h + a)
    return np.where(np.isfinite(money), money, norm.cdf(x["spread_line"].to_numpy(float) / SIGMA))


def n1h(f: pd.DataFrame, seasons) -> pd.Series:
    """The football model, every season forecast from earlier ones (as `base_season` in round 6)."""
    out = [qb2.fit(f[f["season"] < s], s, offset=True).predict(f[f["season"] == s]) for s in seasons]
    return pd.concat(out)


def situations(x: pd.DataFrame, line: np.ndarray) -> pd.DataFrame:
    """The columns named in SITUATIONS. `line` is the logit of the line; a missing input means no correction (zero)."""
    z = pd.DataFrame(index=x.index)
    c = lambda k: x[k].astype("float64")  # noqa: E731
    home, week, reg = 1.0 - c("neutral_site"), x["week"], (x["game_type"] == "REG").to_numpy()
    spread = c("spread_line")
    rh, ra = c("home_rest"), c("away_rest")
    z["home"] = home
    z["home_drift"] = home * (x["season"] - 2003.5) / 5
    z["home_underdog"] = home * (spread < 0)
    z["home_division"] = home * c("div_game")
    z["home_late"] = home * (reg & (week >= 14))
    bye_h, bye_a = (rh >= 13) & reg & (week > 1), (ra >= 13) & reg & (week > 1)
    z["bye_diff"] = bye_h.astype(float) - bye_a.astype(float)
    z["rest_diff"] = np.where(reg & (week > 1) & ~bye_h & ~bye_a, (rh - ra).clip(-4, 4), 0.0)
    z["travel"] = c("travel_away_kmi") - c("travel_home_kmi")
    z["last_season"] = np.where(reg & (week <= 4), c("last_margin_diff"), 0.0)
    z["qb_change"] = c("qb_change_diff")
    z["football_close"] = np.where(spread.abs() <= 3, logit(x["N1h"]) - line, 0.0)
    z.loc[x["N1h"].isna(), "football_close"] = 0.0
    z["total"] = line * (c("total_line") - 42) / 5
    z["favourite"] = line * np.abs(line)
    z["division_scale"] = line * c("div_game")
    return z[list(SITUATIONS)].fillna(0.0)


# ------------------------------------------------------------------ fitting
def fit(X, y, offset, tau) -> np.ndarray:
    """Logistic regression with a fixed offset and a normal prior of size tau (one per column; np.inf = free) on each coefficient. Newton steps."""
    X, y, offset = np.asarray(X, float), np.asarray(y, float), np.asarray(offset, float)
    pen, b = 1.0 / np.square(np.broadcast_to(np.asarray(tau, float), X.shape[1])), np.zeros(X.shape[1])
    for _ in range(50):
        p = expit(offset + X @ b)
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + np.diag(pen), X.T @ (y - p) - pen * b)
        b += step
        if np.abs(step).max() < 1e-10:
            return b
    raise ValueError("the fit did not converge")


# ------------------------------------------------------------------ the screen on 1999-2008
def z_clustered(X, y, weeks) -> tuple[float, float]:
    """Coefficient of the last column and its z value, weeks as clusters."""
    b = fit(X, y, np.zeros(len(y)), np.inf)
    p = expit(X @ b)
    A = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X)
    S = np.zeros((weeks.max() + 1, X.shape[1]))
    np.add.at(S, weeks, X * (y - p)[:, None])
    return float(b[-1]), float(b[-1] / np.sqrt((A @ (S.T @ S) @ A)[-1, -1]))


def screen_table(Z, line, y, season, weeks, has_n1h) -> pd.DataFrame:
    """Each situation on its own, added to a fitted home constant and a fitted slope of the line, so that neither can pose as a situation."""
    rows = {}
    for k, sign in SITUATIONS.items():
        use = has_n1h if k == "football_close" else np.ones(len(y), bool)
        x = Z[k].to_numpy()
        sd = x[use].std()
        base = np.column_stack([line] if k == "home" else [Z["home"], line])
        X = np.column_stack([base, x / sd])
        b, z = z_clustered(X[use], y[use], weeks[use])
        years = np.unique(season[use])
        early = use & (season <= np.median(years))
        late = use & ~(season <= np.median(years))
        half = [fit(X[m], y[m], np.zeros(m.sum()), np.inf)[-1] for m in (early, late)]
        gain = np.zeros(len(y))
        scored = [s for s in years if s >= years[0] + 4 - (k == "football_close")]
        for s in scored:                                                         # what a shrunk correction, fitted on earlier seasons, would have been worth
            tr, te = use & (season < s), season == s
            free = [np.inf] * base.shape[1]
            b0, b1 = fit(base[tr], y[tr], np.zeros(tr.sum()), free), fit(X[tr], y[tr], np.zeros(tr.sum()), [*free, TAU])
            gain[te] = logloss(y[te], X[te] @ b1) - logloss(y[te], base[te] @ b0)
        forward = gain[np.isin(season, scored)].mean()
        right = z * sign > 0 if sign else True
        rows[k] = {"expected": {1: "+", -1: "-", 0: "either"}[sign], "logit_per_sd": b, "z": z, "first_half": half[0], "second_half": half[1], "forward_logloss": forward,
                   "holds": bool(abs(z) >= 2 and right and half[0] * half[1] > 0 and forward < 0)}
    return pd.DataFrame(rows).T


def screen(cfg, p2, n_sim: int = 1000) -> None:
    f = build(cfg, p2, LAST_TRAINING)
    f = f.merge(direct_lines(cfg, LAST_TRAINING), on="game_id", validate="1:1")
    f["N1h"] = f["game_id"].map(n1h(f, range(FIRST_N1H, LAST_TRAINING + 1)))
    line = logit(norm.cdf(f["spread_line"].to_numpy(float) / SIGMA))             # the spread in every season, as moneylines start in 2006
    y, season = f["home_win"].to_numpy(float), f["season"].to_numpy()
    weeks = pd.factorize(f["season"] * 100 + f["week"])[0]
    Z, has = situations(f, line), f["N1h"].notna().to_numpy()
    print("games", len(f), "of which with a football forecast", int(has.sum()), "| favourite won:", round(float(((line > 0) == (y == 1))[line != 0].mean()), 4), "| log loss of the line:", round(float(logloss(y, line).mean()), 5))
    t = screen_table(Z, line, y, season, weeks, has)
    print(t.to_string(float_format=lambda v: f"{v:+.4f}"))
    p0 = expit(np.column_stack([Z["home"], line]) @ fit(np.column_stack([Z["home"], line]), y, np.zeros(len(y)), np.inf))
    rng, best, held, chi = np.random.default_rng(7), [], [], []
    for _ in range(n_sim):                                                       # the same screen on results drawn from the line itself: what chance alone gives
        s = screen_table(Z, line, (rng.random(len(y)) < p0).astype(float), season, weeks, has)
        best.append(s["z"].abs().max()), held.append(s["holds"].sum()), chi.append((s["z"].astype(float) ** 2).sum())
    best, held, chi = np.array(best, float), np.array(held), np.array(chi, float)
    print(f"looked at {len(t)}; largest |z| {t['z'].abs().max():.2f}; by chance alone the largest is {np.median(best):.2f} in the middle and {np.quantile(best, 0.95):.2f} at the 95% mark "
          f"(share of chance runs at least as large: {(best >= t['z'].abs().max()).mean():.3f})")
    print(f"held up {int(t['holds'].sum())}; by chance {held.mean():.2f} on average, at least one in {(held > 0).mean():.2f} of the runs, at least as many in {(held >= t['holds'].sum()).mean():.3f}")
    print(f"all together: sum of z squared {(t['z'].astype(float) ** 2).sum():.1f}, by chance {chi.mean():.1f}; at least as large in {(chi >= (t['z'].astype(float) ** 2).sum()).mean():.3f}")


# ------------------------------------------------------------------ the forecasts, 2011-2021
def design(Z: pd.DataFrame, cols: list[str], train: np.ndarray) -> np.ndarray:
    """In standard deviations of the training games. Travel counts from its average at home, so that it says nothing about home advantage itself (the screen had a home constant beside it)."""
    Z = Z.copy()
    at_home = (Z["home"] == 1).to_numpy()
    Z["travel"] -= np.where(at_home, Z.loc[train & at_home, "travel"].mean(), 0.0)
    return Z[cols].to_numpy() / Z.loc[train, cols].std().replace(0.0, 1.0).to_numpy()


def table(f: pd.DataFrame, lines: pd.DataFrame, football: pd.Series) -> pd.DataFrame:
    x = f.merge(lines, on="game_id", how="left", validate="1:1")
    x["N1h"] = x["game_id"].map(football)
    x["market"] = market(x)
    if x["market"].isna().any() or x.loc[x["season"] >= FIRST_N1H, "N1h"].isna().any():
        raise SystemExit("VOID: a game without a line or without a football forecast")
    return x


def forecast(x: pd.DataFrame, y: np.ndarray, tau: float = TAU, seasons=range(FIRST, LAST + 1), variants=VARIANTS) -> tuple[pd.DataFrame, dict]:
    """The line's logit plus a shrunk correction, fitted for each season on all earlier ones since 1999. No situation, no change: the line comes out exactly."""
    season, line = x["season"].to_numpy(), logit(x["market"])
    Z = situations(x, line)
    out, coef = x.loc[x["season"].isin(seasons), ["game_id", "season", "week", "market"]].assign(y=y[np.isin(season, seasons)]), {k: {} for k in variants}
    for k, cols in variants.items():
        for s in seasons:
            tr, te = season < s, season == s
            X = design(Z, cols, tr)
            b = fit(X[tr], y[tr], line[tr], tau)
            out.loc[te[np.isin(season, seasons)], k] = expit(line[te] + X[te] @ b)
            coef[k][int(s)] = dict(zip(cols, b.round(4).tolist()))
    return out.reset_index(drop=True), coef


def changed_picks(P: pd.DataFrame, names) -> dict:
    """The only games that can move the share of winners. A line that is exactly even counts as a pick for the visitors, as in round 6, so those games are shown apart."""
    old, right, even = P[REFERENCE] > 0.5, P["y"] == 1, (P[REFERENCE] - 0.5).abs() < 1e-12
    out = {}
    for k in names:
        c = (P[k] > 0.5) != old
        out[k] = {n: {"changed": int(m.sum()), "right_now": int(((P[k] > 0.5) == right)[m].sum()), "right_before": int((old == right)[m].sum())} for n, m in (("all", c), ("line_exactly_even", c & even))}
    return out


def inputs(cfg, p2) -> tuple[pd.DataFrame, pd.Series]:
    """Everything except lines and results of 2009-2021. The football forecasts of 2009-2021 are the saved ones of round 6 (inputs only, `y` is not read)."""
    f = build(cfg, p2, LAST)
    assert f.loc[f["season"] > LAST_TRAINING, ["home_win", "margin", "home_score", "away_score", "total"]].isna().all().all()
    saved = pd.read_csv(ROUND6 / "round6_per_game.csv.gz", usecols=["game_id", "N1h"]).set_index("game_id")["N1h"]
    own = n1h(f, range(FIRST_N1H, LAST_TRAINING + 2))
    now = own[own.index.str.startswith(str(LAST_TRAINING + 1))]                  # 2009, fitted on 1999-2008: must be what round 6 saved
    gap = float((now - saved.reindex(now.index)).abs().max())
    print("games", len(f), "| football forecast for 2009, largest difference to the saved one:", gap)
    if not gap < 1e-6 or set(saved.index) != set(f.loc[f["season"] > LAST_TRAINING, "game_id"]):
        raise SystemExit("VOID: the football model or the list of games is not that of round 6; nothing was opened")
    return f, pd.concat([own.drop(now.index), saved])


def same_market(x: pd.DataFrame) -> None:
    saved = pd.read_csv(ROUND6 / "round6_market_per_game.csv.gz", usecols=["game_id", "market"]).set_index("game_id")["market"]
    mine = x[x["season"] >= FIRST].set_index("game_id")["market"]
    gap = float((mine - saved.reindex(mine.index)).abs().max())
    print("the reference, largest difference to the saved one of round 6:", gap)
    if not gap < 1e-6 or len(mine) != len(saved):
        raise SystemExit("VOID: the reference is not the betting line of round 6; nothing was scored")


def verdict(P: pd.DataFrame, coef: dict) -> dict:
    others = [k for k in VARIANTS if k != PRIMARY]
    r = report(P, REFERENCE, PRIMARY, others, NEED, FORWARD_FROM)
    r |= {"changed_picks": changed_picks(P, VARIANTS), "coefficients": coef}
    show(r)
    for k, v in r["changed_picks"].items():
        a = r["models"][k]["accuracy_minus_reference"]
        print(f"{k}: {json.dumps(v)} | winners {100 * a['value']:+.2f} points ({100 * a['ci_low']:+.2f}, {100 * a['ci_high']:+.2f})")
    print("corrections in logit per standard deviation, first and last season:", {k: {s: coef[k][s] for s in (FIRST, LAST)} for k in coef})
    return r


# ------------------------------------------------------------------ rehearsal: results from 2009 on are invented
def rehearse(cfg, p2, runs: int = 300) -> None:
    f, football = inputs(cfg, p2)
    x = table(f, direct_lines(cfg, LAST), football)
    same_market(x)
    season, line, truth = x["season"].to_numpy(), logit(x["market"]), x["home_win"].to_numpy(float)
    train = season <= LAST_TRAINING
    X = design(situations(x, line), VARIANTS[PRIMARY], train)
    b = fit(X[train], truth[train], line[train], np.inf)                         # 1999-2008 without shrinkage
    print("corrections on 1999-2008 without shrinkage:", dict(zip(VARIANTS[PRIMARY], b.round(3).tolist())))
    invent = lambda size, rng: np.where(train, np.nan_to_num(truth), (rng.random(len(x)) < expit(line + size * (X @ b))).astype(float))  # noqa: E731
    y = invent(0, np.random.default_rng(1))
    P, _ = forecast(x, y, tau=1e-9)
    assert max(float((P[k] - P["market"]).abs().max()) for k in VARIANTS) < 1e-9, "without a correction the line must come out"
    P, _ = forecast(x, y)
    y2 = np.where(season >= 2015, 1 - y, y)
    Q, _ = forecast(x, y2)
    m = (P["season"] <= 2015).to_numpy()
    assert (P.loc[m, list(VARIANTS)] == Q.loc[m, list(VARIANTS)]).all().all() and (P.loc[~m, PRIMARY] != Q.loc[~m, PRIMARY]).any(), "a forecast may only depend on earlier seasons"
    assert np.isfinite(P[list(VARIANTS)].to_numpy()).all() and len(P) == P["game_id"].nunique()
    for size, name in ((0, "the line is right"), (4, "the 1999-2008 corrections are true and four times as large")):
        print(f"\nREHEARSAL, invented results, {name}: nothing below says anything about a model")
        verdict(*forecast(x, invent(size, np.random.default_rng(11 + size))))
    te = season >= FIRST
    print("\nhow often the primary would be adopted, invented results,", runs, "runs each; and what the correction could be worth if it were exactly right")
    for size in (0, 0.5, 1, 2):
        hits, diffs, acc = 0, [], []
        for i in range(runs):
            P, _ = forecast(x, invent(size, np.random.default_rng(int(1000 * (size + 1)) + i)), variants={PRIMARY: VARIANTS[PRIMARY]})
            z = P["y"].to_numpy()
            d = logloss(z, logit(P[PRIMARY])) - logloss(z, logit(P["market"]))
            g = np.array([f"{a}-{w}" for a, w in zip(P["season"], P["week"])])
            hits += bool(np.quantile(bootstrap_means(d, g, 1000, SEED), 0.95) < 0 and (pd.Series(d).groupby(P["season"]).mean() < 0).sum() >= NEED)
            diffs.append(d.mean()), acc.append((((P[PRIMARY] > 0.5) == (z == 1)).mean() - ((P["market"] > 0.5) == (z == 1)).mean()))
        t = line[te] + size * (X @ b)[te]
        best = float((np.maximum(expit(t), 1 - expit(t)) - np.where(line[te] > 0, expit(t), 1 - expit(t))).mean())
        print(f"  effect x{size}: adopted {hits / runs:.2f}, log loss {np.mean(diffs):+.5f} (spread {np.std(diffs):.5f}), winners {100 * np.mean(acc):+.3f} points (spread {100 * np.std(acc):.3f}); a perfect correction: {100 * best:+.3f} points")


def main() -> None:
    cfg, p2, p3 = load_config(), load_phase2_config(), load_phase3_config()
    if "--screen" in sys.argv:
        return screen(cfg, p2, next((int(a) for a in sys.argv if a.isdigit()), 1000))
    if "--rehearse" in sys.argv:
        return rehearse(cfg, p2, next((int(a) for a in sys.argv if a.isdigit()), 300))
    if sys.argv[1:]:
        raise SystemExit("--screen, --rehearse or nothing")                      # a mistyped option must not open the window
    f, football = inputs(cfg, p2)
    why = "round 7 (docs/research/PREREG_ROUND7_residual.md): one primary and one secondary correction of the betting line against the plain line, 2011-2021 (2009-2010 for fitting only), development seasons used before"
    b = S.authorize(cfg, p2, p3, "confirm", comparison=ID, reason=why)            # first: this one needs a fully committed window log
    a = S.authorize(cfg, p2, p3, "tune", reason=why)
    lines = pd.concat([direct_lines(cfg, LAST_TRAINING), MK.load_market(cfg, a)[LINES], MK.load_market(cfg, b, comparison=ID)[LINES]], ignore_index=True)
    x = table(f, lines, football)
    same_market(x)
    y = x["home_win"].fillna(x["game_id"].map(pd.read_csv(ROUND6 / "round6_per_game.csv.gz", usecols=["game_id", "y"]).set_index("game_id")["y"])).to_numpy(float)
    assert np.isin(y, (0.0, 1.0)).all()
    P, coef = forecast(x, y)
    r = verdict(P, coef)
    run_id = uuid.uuid4().hex[:12]
    P.to_csv(MINE / "residual_per_game.csv.gz", index=False, float_format="%.8f")
    (MINE / "residual.json").write_text(json.dumps({"run_id": run_id, "label": "2011-2021, development seasons used before; 2 variants", **r}, indent=1, default=float) + "\n")
    S.record_completed(cfg, p3, window="confirm", comparison=ID, run_id=run_id)


if __name__ == "__main__":
    main()
