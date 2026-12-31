"""Round 8, OLDER GAMES: a team rating whose settings were learned on NFL and AFL games of 1966-1989. Rules: docs/research/PREREG_ROUND8_older.md.

FOOTBALL-ONLY (the primary). The rating reads dates, teams, sites and final scores. No betting line enters it or its settings.
The secondary `older_spread_taught` is MARKET-INFORMED BY TRAINING: its settings were learned from the spreads of 1979-1998.

    PYTHONPATH=. python experiments/phase3/round8/older.py --old --csv FILE   # stage 1, 1970-1989; prints the saved result of the one fresh test on 1990-1998
    PYTHONPATH=. python experiments/phase3/round8/older.py --training         # stage 2, seasons 1999-2008 only
    PYTHONPATH=. python experiments/phase3/round8/older.py --rehearse         # 2009-2021 with invented results: checks the code, shows nothing about any model
    PYTHONPATH=. python experiments/phase3/round8/older.py                    # the one real run (not made)

Old games: Spreadspoke "NFL scores and betting data", CC BY-NC-SA 4.0. Used for research only; its rows are not stored in this repository.
"""
from __future__ import annotations

import json
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.settings import load_data_cfg
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation.bootstrap import bootstrap_means, mean_ci
from nflpred.evaluation.metrics import brier_per_game, logloss_per_game
from nflpred.evaluation.multiplicity import analyze_family
from nflpred.features import labels, pit
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.features.elo import elo_chain
from nflpred.features.ratings import RatingSpec, margin_observations, ratings_table, team_index
from nflpred.models import qb2
from nflpred.phase3_config import load_phase3_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FRESH = HERE / "older_fresh_1990_1998.json"
ID = "R8_older_games_2009_2021"
LAST_TRAINING, LAST, SCORED = 2008, 2021, range(2009, 2022)
PRIMARY = "older"                            # N1h with score_margin_edge replaced by the new rating
COLUMN = {"older": "older_edge", "older_spread_taught": "older_spread_edge"}
NEED = 9                                     # seasons of 13
N_BOOT, SEED = 4000, 20261231
SD = 13.5                                    # points; only a unit: 1.0 below means 13.5 points
SIGMA = 13.86                                # the project's published spread-to-win constant


# ------------------------------------------------------------------ the rating: a state-space (Kalman) model of the score margin
@dataclass(frozen=True)
class Settings:
    """Variances in units of the variance of one game around its expectation. Chosen on 1970-1989 as the middle of the best region, not its lowest point."""
    week: float = 0.002                      # how much a team's true strength moves per week
    summer: float = 0.05                     # how much it moves between seasons, on top of `carry`
    carry: float = 0.72                      # share of last season's strength that is kept
    start: float = 0.25                      # uncertainty of a team never seen
    home_drift: float = 0.00015              # how much the home field moves from season to season
    home_start: float = 0.2                  # 2.7 points
    new_team: float = -0.5                   # an expansion team starts 6.75 points below average
    cap: float = 2.0                         # margins are bent: cap x tanh(margin / cap), so 27 points count as 20.6
    win: float = 0.15                        # a win is worth 2 points on top of its margin


FROZEN = Settings()
# MARKET-INFORMED BY TRAINING: settings that came closest to the closing spreads of 1979-1998 (middle of the best 15 of 319). Not football-only.
SPREAD_TAUGHT = Settings(week=0.0029, summer=0.0736, carry=0.8137, home_drift=0.0002, cap=2.1913, win=0.3093)


def _ns(t) -> np.ndarray:
    return pd.DatetimeIndex(t).as_unit("ns").asi8


def rating(f: pd.DataFrame, p: Settings = FROZEN) -> pd.DataFrame:
    """Expected (bent) margin of the home side and its variance, for every row of `f`. A score is used only if it was available strictly before the cutoff.
    `f` needs season, home_team, away_team, neutral_site, margin (missing = not used), kickoff_utc, cutoff_utc, score_available_at."""
    teams = sorted(set(f["home_team"]) | set(f["away_team"]))
    ix, n = {t: i for i, t in enumerate(teams)}, len(teams)
    a, b = f["home_team"].map(ix).to_numpy(), f["away_team"].map(ix).to_numpy()
    at_home = 1.0 - f["neutral_site"].fillna(False).astype(float).to_numpy()
    m = f["margin"].to_numpy(float)
    y = p.cap * np.tanh(np.clip(m, -60, 60) / SD / p.cap) + p.win * np.sign(m)
    season, known, cut = f["season"].to_numpy(int), _ns(f["score_available_at"]), _ns(f["cutoff_utc"])
    order = np.lexsort((_ns(f["kickoff_utc"]), known))
    order = order[np.isfinite(y[order])]
    x, P, d = np.zeros(n + 1), np.eye(n + 1) * p.start, np.arange(n)          # n strengths and, last, the home field
    x[n], P[n, n] = p.home_start, 0.01
    now = season.min()
    seen = np.isin(d, np.r_[a[season == now], b[season == now]])
    mu, var, r_home, r_away, home = (np.full(len(f), np.nan) for _ in range(5))
    by = np.argsort(cut, kind="stable")
    times, first = np.unique(cut[by], return_index=True)
    k, last = 0, None
    for c, rows in zip(times, np.split(by, first[1:])):
        while k < len(order) and known[order[k]] < c:
            i = order[k]
            k += 1
            v = P[:, a[i]] - P[:, b[i]] + at_home[i] * P[:, n]
            gain = v / (v[a[i]] - v[b[i]] + at_home[i] * v[n] + 1.0)
            x += gain * (y[i] - (x[a[i]] - x[b[i]] + at_home[i] * x[n]))
            P -= np.outer(gain, v)
        s = season[rows[0]]
        if s != now:
            x[:n] *= p.carry
            P[:n, :] *= p.carry
            P[:, :n] *= p.carry
            P[d, d] += p.summer
            P[n, n] += p.home_drift
            for t in np.setdiff1d(np.r_[a[season == s], b[season == s]], np.flatnonzero(seen)):
                seen[t], x[t] = True, p.new_team
                P[t, :] = P[:, t] = 0.0
                P[t, t] = p.start
            now = s
        elif last is not None:
            P[d, d] += p.week * min((c - last) / 86_400e9, 14.0) / 7.0         # a strike is not two months of football
        last = c
        A, B, h = a[rows], b[rows], at_home[rows]
        r_home[rows], r_away[rows], home[rows] = x[A], x[B], x[n]
        mu[rows] = x[A] - x[B] + h * x[n]
        var[rows] = P[A, A] + P[B, B] - 2 * P[A, B] + h * (P[n, n] + 2 * P[A, n] - 2 * P[B, n])
    # `edge`: expected margin in points, pulled towards zero when the strengths are uncertain
    return pd.DataFrame({"edge": SD * mu / np.sqrt(1 + var), "r_home": SD * r_home, "r_away": SD * r_away, "home_field": SD * home, "var": var}, index=f.index)


# ------------------------------------------------------------------ stage 1: the old games
TEAMS = {"Arizona Cardinals": "ARI", "Phoenix Cardinals": "ARI", "St. Louis Cardinals": "ARI", "Los Angeles Raiders": "LV", "Oakland Raiders": "LV", "San Diego Chargers": "LAC",
         "Houston Oilers": "TEN", "Tennessee Oilers": "TEN", "Baltimore Colts": "IND", "Indianapolis Colts": "IND", "Los Angeles Rams": "LA", "St. Louis Rams": "LA", "Boston Patriots": "NE",
         "New England Patriots": "NE", "Baltimore Ravens": "BAL", "Cleveland Browns": "BAL",              # the players of the old Browns became the Ravens; the Browns of 1999 are a new team
         "San Francisco 49ers": "SF", "Dallas Cowboys": "DAL", "Miami Dolphins": "MIA", "Denver Broncos": "DEN", "Pittsburgh Steelers": "PIT", "Washington Redskins": "WAS",
         "Minnesota Vikings": "MIN", "Buffalo Bills": "BUF", "Chicago Bears": "CHI", "Philadelphia Eagles": "PHI", "New York Giants": "NYG", "Green Bay Packers": "GB", "Kansas City Chiefs": "KC",
         "New York Jets": "NYJ", "New Orleans Saints": "NO", "Seattle Seahawks": "SEA", "Atlanta Falcons": "ATL", "Detroit Lions": "DET", "Cincinnati Bengals": "CIN", "Tampa Bay Buccaneers": "TB",
         "Jacksonville Jaguars": "JAX", "Carolina Panthers": "CAR"}
FAVOURITES = {"LVR": "LV", "LAR": "LA", "CLE": "BAL"}


def old_games(csv: Path, last: int) -> pd.DataFrame:
    """The file has dates but no kickoff times: every game counts as known from the next morning on, and nothing of the same day is used."""
    d = pd.read_csv(csv)
    d = d[d["schedule_season"] <= last].reset_index(drop=True)
    day = pd.to_datetime(d["schedule_date"], format="%m/%d/%Y").dt.tz_localize("UTC")
    f = pd.DataFrame({"season": d["schedule_season"].astype(int), "gameday": day, "home_team": d["team_home"].map(TEAMS), "away_team": d["team_away"].map(TEAMS), "home_score": d["score_home"],
                      "away_score": d["score_away"], "neutral_site": d["stadium_neutral"].astype(bool), "is_playoff": d["schedule_playoff"].astype(int)})
    f["game_id"] = f["season"].astype(str) + "_" + day.dt.strftime("%m%d") + "_" + f["away_team"] + "_" + f["home_team"]
    f["kickoff_utc"], f["cutoff_utc"], f["score_available_at"] = day + pd.Timedelta(hours=18), day + pd.Timedelta(hours=16), day + pd.Timedelta(hours=32)
    fav, s = d["team_favorite_id"].replace(FAVOURITES), d["spread_favorite"].abs()
    assert (fav.isna() | (fav == "PICK") | (fav == f["home_team"]) | (fav == f["away_team"])).all() and not f["game_id"].duplicated().any()
    f["spread"] = np.where(fav.isna(), np.nan, np.where(fav == "PICK", 0.0, np.where(fav == f["home_team"], s, -s)))
    f["block"] = (day - pd.Timedelta(days=1)).dt.tz_localize(None).dt.to_period("W-SUN").astype(str)       # weeks from Tuesday to Monday, by date: week numbers of 1990 are wrong in places
    f["margin"] = f["home_score"] - f["away_score"]
    f["home_win"], f["tie"] = (f["margin"] > 0).astype(float), (f["margin"] == 0).astype(int)
    return f.sort_values(["gameday", "game_id"], kind="stable").reset_index(drop=True)


def project_ratings(f: pd.DataFrame) -> pd.DataFrame:
    """Elo and the ridge rating of the score margin exactly as the project has them."""
    c = elo_chain(f)
    elo = (c["pre_home"] - c["pre_away"]).reindex(f["game_id"]).to_numpy() + np.where(f["neutral_site"], 0.0, 55.0)
    ctx = type("Ctx", (), {"history": f, "targets": f})
    t = team_index(f)
    r = ratings_table(margin_observations(ctx, t), RatingSpec("m", "margin", "margin", "score", 180.0, 1.0, 2.0), f, t)
    return pd.DataFrame({"elo": elo, "ridge": r["m_edge"].fillna(0.0).to_numpy(), "neutral": f["neutral_site"].astype(float).to_numpy(), "playoff": f["is_playoff"].astype(float).to_numpy()})


def walk(X, f: pd.DataFrame, seasons, first: int, lam: float = 1.0) -> np.ndarray:
    """Logistic regression on earlier seasons only (standardised, ridge penalty `lam`); ties are left out of every fit."""
    X = np.asarray(X, float).reshape(len(f), -1)
    season, ok, y, out = f["season"].to_numpy(int), (f["tie"] == 0).to_numpy(), f["home_win"].to_numpy(float), np.full(len(f), np.nan)
    pen = np.r_[0.0, np.full(X.shape[1], lam)]
    for s in seasons:
        tr, te = ok & (season >= first) & (season < s), season == s
        m, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd < 1e-9] = 1.0
        Z, b = np.c_[np.ones(tr.sum()), (X[tr] - m) / sd], np.zeros(X.shape[1] + 1)
        for _ in range(50):
            q = 1 / (1 + np.exp(-Z @ b))
            step = np.linalg.solve((Z.T * (q * (1 - q))) @ Z + np.diag(pen), Z.T @ (y[tr] - q) - pen * b)
            b += step
            if np.abs(step).max() < 1e-10:
                break
        out[te] = 1 / (1 + np.exp(-np.c_[np.ones(te.sum()), (X[te] - m) / sd] @ b))
    return out


def hits(p, y) -> np.ndarray:
    return np.where(p == 0.5, 0.5, (p > 0.5) == (y == 1)).astype(float)         # a pick'em line is half a winner


def compare(f: pd.DataFrame, P: dict, pairs, seasons) -> dict:
    """Paired differences on the same games, whole weeks resampled."""
    k = (f["season"].isin(list(seasons)) & (f["tie"] == 0) & np.isfinite(np.column_stack(list(P.values()))).all(axis=1)).to_numpy()
    y, g, season = f["home_win"].to_numpy(float)[k], f["block"].to_numpy()[k], f["season"].to_numpy(int)[k]
    ll, ht = {n: logloss_per_game(y, p[k]) for n, p in P.items()}, {n: hits(p[k], y) for n, p in P.items()}
    out = {"games": int(k.sum()), "models": {n: {"accuracy": float(ht[n].mean()), "winners": float(ht[n].sum()), "logloss": float(ll[n].mean())} for n in P}, "pairs": {}}
    for a, b in pairs:
        d = pd.Series(ll[a] - ll[b]).groupby(season).mean()
        out["pairs"][f"{a} minus {b}"] = {"logloss": mean_ci(ll[a] - ll[b], g, n_boot=N_BOOT, level=0.95, seed=SEED), "accuracy": mean_ci(ht[a] - ht[b], g, n_boot=N_BOOT, level=0.95, seed=SEED),
                                          "seasons_better": int((d < 0).sum()), "seasons": len(d)}
    return out


def show_compare(r: dict) -> None:
    print("games", r["games"], "|", " | ".join(f"{n}: {100 * m['accuracy']:.2f}% {m['logloss']:.5f}" for n, m in r["models"].items()))
    for n, p in r["pairs"].items():
        a, b = p["logloss"], p["accuracy"]
        print(f"  {n:22s} log loss {a['value']:+.5f} ({a['ci_low']:+.5f}, {a['ci_high']:+.5f})  winners {100 * b['value']:+.2f} ({100 * b['ci_low']:+.2f}, {100 * b['ci_high']:+.2f}) points  better {p['seasons_better']}/{p['seasons']}")


def stage1(csv: Path, last: int, seasons) -> dict:
    f = old_games(csv, last)
    P = {"rating": walk(rating(f)["edge"], f, seasons, 1967), "baseline": walk(project_ratings(f), f, seasons, 1967)}
    if min(seasons) >= 1979:
        P["line"] = norm.cdf(f["spread"].to_numpy(float) / SIGMA)
    return compare(f, P, [("rating", "baseline")] + ([("rating", "line"), ("baseline", "line")] if "line" in P else []), seasons)


def old(csv: Path) -> None:
    print("1970-1989, the seasons the settings were chosen on"), show_compare(stage1(csv, 1989, range(1970, 1990)))
    print("1979-1989, same settings, with the betting line"), show_compare(stage1(csv, 1989, range(1979, 1990)))
    if "--fresh" in sys.argv:
        if FRESH.exists():
            raise SystemExit("the fresh test was already made once")
        r = stage1(csv, 1998, range(1990, 1999))
        FRESH.write_text(json.dumps({"label": "1990-1998, one run, settings fixed before", "settings": FROZEN.__dict__, **r}, indent=1, default=float) + "\n")
    if FRESH.exists():
        print("1990-1998, the one fresh test (saved result)"), show_compare(json.loads(FRESH.read_text()))


# ------------------------------------------------------------------ stage 2: modern games
def table(cfg, p2, last: int) -> pd.DataFrame:
    """One row per scheduled game through `last`: the nine facts of N1h, and what the rating needs. Later seasons are cut off before anything is computed."""
    pg = PregameData(cfg, load_data_cfg(cfg))
    dg = pg.table("dim_game")
    dg = dg[dg["season"].astype(int) <= last]
    keep = lambda t: t[t["game_id"].isin(dg["game_id"])]  # noqa: E731
    st, rows = pg.injuries_asof("final")
    ctx = pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, team_game=keep(pg.table("team_game")), qb_game=keep(pg.table("qb_game")), injuries=(keep(st), keep(rows)))
    f = qb2.build_frame(ctx, None)
    return labels.attach_labels(rating_column(f, ctx), dg)


def rating_input(ctx) -> pd.DataFrame:
    h = ctx.history[["game_id", "home_score", "away_score", "score_available_at"]]
    g = ctx.targets[["game_id", "season", "home_team", "away_team", "neutral_site", "kickoff_utc", "cutoff_utc"]].merge(h, on="game_id", how="left", validate="1:1")
    g["margin"] = g["home_score"].astype("float64") - g["away_score"].astype("float64")
    g["score_available_at"] = g["score_available_at"].fillna(pd.Timestamp("2100-01-01", tz="UTC"))       # not played: never known
    return g


def rating_column(f: pd.DataFrame, ctx) -> pd.DataFrame:
    g = rating_input(ctx)
    return f.merge(pd.DataFrame({"game_id": g["game_id"], "older_edge": rating(g)["edge"], "older_spread_edge": rating(g, SPREAD_TAUGHT)["edge"]}), on="game_id", validate="1:1")


def predict(f: pd.DataFrame, seasons) -> pd.DataFrame:
    """N1h as tested, and N1h with one column swapped. Every season is forecast by a model fitted on earlier seasons."""
    d = f[f["tie"] == 0].reset_index(drop=True)
    season = d["season"].to_numpy(int)
    for name, col in {"N1h": "score_margin_edge", **COLUMN}.items():
        x, p = d.assign(score_margin_edge=d[col]), np.full(len(d), np.nan)
        for s in seasons:
            p[season == s] = qb2.fit(x[season < s], s, offset=True).predict(x[season == s]).to_numpy()
        d[name] = p
    d = d[d["season"].isin(list(seasons))]
    d["block"] = d["season"].astype(str) + "-" + d["week"].astype(str)
    return d[["game_id", "season", "week", "block", "home_win", "tie", "N1h", *COLUMN]].reset_index(drop=True)


def report(P: pd.DataFrame, need: int) -> dict:
    y, g, season = P["home_win"].to_numpy(float), P["block"].to_numpy(), P["season"].to_numpy(int)
    r = compare(P, {k: P[k].to_numpy(float) for k in ("N1h", *COLUMN)}, [(k, "N1h") for k in COLUMN], sorted(set(season)))
    d = {k: logloss_per_game(y, P[k].to_numpy(float)) - logloss_per_game(y, P["N1h"].to_numpy(float)) for k in COLUMN}
    others = [k for k in COLUMN if k != PRIMARY]
    fam = analyze_family({k: d[k] for k in others}, g, n_boot=N_BOOT, seed=SEED).to_frame()
    r["primary"], r["rule"] = PRIMARY, {}
    for k in COLUMN:
        up = float(np.quantile(bootstrap_means(d[k], g, N_BOOT, SEED), 0.95)) if k == PRIMARY else float(fam.loc[k, "ci_sim_high"])
        per = {int(s): float(d[k][season == s].mean()) for s in np.unique(season)}
        better = sum(v < -1e-7 for v in per.values())
        r["rule"][k] = {"upper_bound": up, "seasons_better": better, "need": need, "per_season": per, "met": bool(up < 0 and better >= need)}
    r["brier"] = {k: float(brier_per_game(y, P[k].to_numpy(float)).mean()) for k in ("N1h", *COLUMN)}
    return r


def show(r: dict) -> None:
    show_compare(r)
    for k, v in r["rule"].items():
        print(f"  rule, {k}: upper bound {v['upper_bound']:+.5f}, better {v['seasons_better']} (needs {v['need']}) -> {'MET' if v['met'] else 'not met'}")


def pass_chance(P: pd.DataFrame, share: float, n_games: int = 3481, n_sim: int = 4000) -> float:
    """Chance that the primary meets its rule on 13 seasons if its true effect is `share` of the one seen in P: whole weeks of P are drawn, their mean moved to that effect."""
    y = P["home_win"].to_numpy(float)
    d = logloss_per_game(y, P[PRIMARY].to_numpy(float)) - logloss_per_game(y, P["N1h"].to_numpy(float))
    d = d - d.mean() + share * d.mean()
    w = pd.factorize(P["block"])[0]
    total, size, rng = np.bincount(w, d), np.bincount(w), np.random.default_rng(SEED)
    weeks = int(round(n_games / size.mean() / 13))
    i = rng.integers(0, len(size), (n_sim, 13, weeks))
    by_season = total[i].sum(2) / size[i].sum(2)
    mean = total[i].sum((1, 2)) / size[i].sum((1, 2))
    se = np.sqrt(((total[i] - mean[:, None, None] * size[i]) ** 2).sum((1, 2))) / size[i].sum((1, 2))
    return float(np.mean((mean + 1.645 * se < 0) & ((by_season < 0).sum(1) >= NEED)))


def main(mode: str) -> None:
    cfg, p2, p3 = load_config(), load_phase2_config(), load_phase3_config()
    f = table(cfg, p2, LAST_TRAINING if mode == "training" else LAST)
    if mode == "training":
        P = predict(f, range(2003, LAST_TRAINING + 1))
        print("2003-2008, training seasons"), show(report(P, 5))
        print("chance that the primary passes on 2009-2021 if the effect is", {s: round(pass_chance(P, s), 3) for s in (0.0, 0.5, 1.0)}, "of the one seen here")
        return
    if mode == "rehearse":
        rng = np.random.default_rng(7)
        for s, idx in f[f["season"] > LAST_TRAINING].groupby("season").groups.items():
            f.loc[idx, ["home_win", "margin", "tie"]] = f.loc[rng.permutation(np.asarray(idx)), ["home_win", "margin", "tie"]].to_numpy()
        P = predict(f, SCORED)
        assert np.isfinite(P[["N1h", *COLUMN]].to_numpy(float)).all() and not P["game_id"].duplicated().any() and sorted(P["season"].unique()) == list(SCORED)
        print("REHEARSAL, shuffled results: nothing below says anything about a model"), show(report(P, NEED))
        return
    saved = pd.read_csv(ROOT / "experiments" / "phase3" / "round6" / "round6_per_game.csv.gz", usecols=["game_id", "N1h"]).set_index("game_id")["N1h"]
    check = f[f["season"].isin([2009, 2021]) & (f["tie"] == 0)]
    again = pd.concat([qb2.fit(f[f["season"] < s], s, offset=True).predict(check[check["season"] == s]) for s in (2009, 2021)])
    gap = float((again - saved.reindex(again.index)).abs().max())
    print("largest difference to the saved 2009 and 2021 predictions of N1h:", gap)
    if not gap < 1e-6:
        raise SystemExit("VOID: the reference model does not reproduce its saved predictions; nothing was opened")
    why = "round 8 (docs/research/PREREG_ROUND8_older.md): a score rating whose settings were learned on 1966-1989, one primary and one secondary variant, development seasons 2009-2021"
    confirm = S.authorize(cfg, p2, p3, "confirm", comparison=ID, reason=why)       # first: this one needs a fully committed window log
    tune = S.authorize(cfg, p2, p3, "tune", reason=why)
    assert sorted([*tune.seasons, *confirm.seasons]) == list(SCORED)
    P = predict(f, SCORED)
    r = report(P, NEED)
    run_id = uuid.uuid4().hex[:12]
    P.to_csv(HERE / "older_per_game.csv.gz", index=False, float_format="%.8f")
    (HERE / "older.json").write_text(json.dumps({"run_id": run_id, "label": "2009-2021, development seasons used before; older = football-only, older_spread_taught = market-informed by training", **r}, indent=1, default=float) + "\n")
    S.record_completed(cfg, p3, window="confirm", comparison=ID, run_id=run_id)
    show(r)


if __name__ == "__main__":
    if "--old" in sys.argv:
        old(Path(sys.argv[sys.argv.index("--csv") + 1]))
    else:
        main("rehearse" if "--rehearse" in sys.argv else "training" if "--training" in sys.argv else "real")
