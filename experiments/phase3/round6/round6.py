"""Round 6, football-only models (Track A), 2009-2021. Rules: docs/research/PREREG_ROUND6_2026-12-31.md, committed before the first real run. Run once.

    PYTHONPATH=. python experiments/phase3/round6/round6.py --rehearse     # results shuffled within each season: checks the code, shows nothing about any model
    PYTHONPATH=. python experiments/phase3/round6/round6.py
Needs requirements-experiments.txt (XGBoost, LightGBM, CatBoost). Never install those where the live routine runs.
"""
from __future__ import annotations

import json
import sys
import uuid
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.settings import load_data_cfg
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation.bootstrap import bootstrap_means, mean_ci
from nflpred.evaluation.calibration import calibration_slope_intercept
from nflpred.evaluation.metrics import brier_per_game, expected_calibration_error, logloss_per_game
from nflpred.evaluation.multiplicity import analyze_family
from nflpred.evaluation.straight_up import clopper_pearson
from nflpred.features import labels, pit
from nflpred.features import round6 as R6
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.features.qb_change import qb_change
from nflpred.features import qb
from nflpred.models import game_model as G
from nflpred.models import qb2
from nflpred.models.qb_plus import recency_intercept
from nflpred.phase3_config import load_phase3_config

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", message="Skipping features without any observed values")      # snap counts start in 2013: before that the columns are left out of the fit
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ID = "R6_football_2009_2021"
SCORED, FIRST_BASE = range(2009, 2022), 2004                                    # base logits for the training rows of the added learners start in 2004
SEEDS, N_BOOT, SEED = 5, 4000, 20261231
F = list(qb2.spec().features)
UP = ("elo_diff", "score_margin_edge", "qb_exp_value_diff", "qb_change_diff", "rest_diff")
MONO = [1 if c in UP else 0 for c in F]
ADD = {"success_rate": ["pass_success_edge", "rush_success_edge"], "close_game_epa": ["pass_epa_comp_edge", "rush_epa_comp_edge"], "snap_injuries": ["snaps_lost_off_diff", "snaps_lost_def_diff"]}
PRIMARY = "qb_value_2"
SECONDARY = [*ADD, "last_10_seasons", "xgb_added", "lgb_added", "cat_added", "xgb_alone", "lgb_alone", "cat_alone", "neural_net", "bayes_logit", "platt", "isotonic", "average", "stack"]
AVERAGE = ["N1h", "margin_head", "xgb_added", "lgb_added", "cat_added", "neural_net"]
STACK = ["N1h", "margin_head", "lgb_alone", "neural_net"]
D: dict = {}


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


# ------------------------------------------------------------------ inputs
def frame(cfg, p2, last: int) -> pd.DataFrame:
    pg = PregameData(cfg, load_data_cfg(cfg))
    dg = pg.table("dim_game")
    dg = dg[dg["season"].astype(int) <= last]
    keep = lambda t: t[t["game_id"].isin(dg["game_id"])]  # noqa: E731
    st, rows = pg.injuries_asof("final")
    ctx = pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, team_game=keep(pg.table("team_game")), qb_game=keep(pg.table("qb_game")), injuries=(keep(st), keep(rows)))
    f = qb2.build_frame(ctx, None).set_index("game_id")
    pick = json.loads((HERE / "qb_screen.json").read_text())["chosen"]
    spec = R6.QBSpec(pick["runs"], pick["opponent"], pick["half_life"], pick["prior"], pick["draft"])
    raw = ROOT / "data" / "v1" / "raw" / "pbp"
    with ProcessPoolExecutor(4) as ex:
        runs = pd.concat(ex.map(R6.quarterback_runs, [raw / f"play_by_play_{s}.csv.gz" for s in range(1999, last + 1)]), ignore_index=True)
    with R6.second_version(ctx, R6.events(ctx, runs, spec), spec, R6.draft_x(pg.table("dim_player")), pick["draft_slope"], pick["draft_centre"]):
        v2 = pd.DataFrame({"v2_exp": qb.qb_expected_value(ctx)["qb_exp_value_diff"], "v2_change": qb_change(ctx)["qb_change_diff"]})
    f = f.join([v2, R6.extra_ratings(ctx), R6.snap_injuries(ctx, keep(pg.table("player_game_snaps")))], validate="1:1").reset_index(names="game_id")
    return labels.attach_labels(f, dg)


# ------------------------------------------------------------------ learners
def linear(tr, te, target, features, offset=True):
    m = G.logreg_factory().fit(tr[features], tr["home_win"])
    b = recency_intercept(m.decision_function(tr[features]), tr["home_win"], tr["season"], target) if offset else 0.0
    return expit(m.decision_function(te[features]) + b)


def bayes(tr, te, target):
    """Logistic regression with a normal prior; the posterior (Laplace) uncertainty of the coefficients widens each forecast."""
    m = G.logreg_factory().fit(tr[F], tr["home_win"])
    prep, lr = m[:-1], m[-1]
    X, Z = np.column_stack([np.ones(len(tr)), prep.transform(tr[F])]), np.column_stack([np.ones(len(te)), prep.transform(te[F])])
    p = lr.predict_proba(prep.transform(tr[F]))[:, 1]
    prior = np.eye(X.shape[1]) / lr.C
    prior[0, 0] = 1e-6
    V = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X + prior)
    b = recency_intercept(m.decision_function(tr[F]), tr["home_win"], tr["season"], target)
    mu, var = m.decision_function(te[F]) + b, np.einsum("ij,jk,ik->i", Z, V, Z)
    return expit(mu / np.sqrt(1 + np.pi * var / 8))


def boosters(tr, te, base_tr, base_te, tag) -> dict:
    """Fixed settings from docs/research/MODEL_RESEARCH_2026-12-31.md section 2. `added` starts from N1h's logit; `alone` starts from nothing and gets twice the rounds at twice the rate."""
    import catboost
    import lightgbm
    import xgboost
    y, out = tr["home_win"].to_numpy(float), {}
    X, Z = tr[F].astype(float), te[F].astype(float)
    alone = base_tr is None
    rate, rounds = (0.02, 400) if alone else (0.01, 200)
    b0, b1 = (None, 0.0) if alone else (base_tr, base_te)
    res = {"xgb": [], "lgb": [], "cat": []}
    for seed in range(SEEDS):
        dm = xgboost.DMatrix(X, y, base_margin=b0)
        m = xgboost.train({"objective": "binary:logistic", "tree_method": "hist", "max_depth": 2, "eta": rate, "min_child_weight": 50, "reg_lambda": 10, "subsample": 0.8, "colsample_bytree": 0.8,
                           "monotone_constraints": tuple(MONO), "seed": seed, "nthread": 1}, dm, rounds)
        res["xgb"].append(m.predict(xgboost.DMatrix(Z, base_margin=None if alone else base_te), output_margin=True))
        m = lightgbm.train({"objective": "binary", "max_depth": 2, "num_leaves": 4, "learning_rate": rate, "min_data_in_leaf": 200, "lambda_l2": 10, "feature_fraction": 0.8, "bagging_fraction": 0.8,
                            "bagging_freq": 1, "monotone_constraints": MONO, "monotone_constraints_method": "advanced", "deterministic": True, "force_row_wise": True, "seed": seed, "num_threads": 1, "verbose": -1},
                           lightgbm.Dataset(X, y, init_score=b0), rounds)
        res["lgb"].append(m.predict(Z, raw_score=True) + b1)
        m = catboost.CatBoostClassifier(loss_function="Logloss", depth=2, learning_rate=rate, iterations=rounds, l2_leaf_reg=30, bootstrap_type="Bernoulli", subsample=0.8, boosting_type="Ordered", has_time=True,
                                        monotone_constraints=MONO, random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False, **({} if alone else {"model_shrink_rate": 0}))
        m.fit(catboost.Pool(X, y, baseline=b0))
        res["cat"].append(m.predict(catboost.Pool(Z, baseline=None if alone else base_te), prediction_type="RawFormulaVal"))
    for k, v in res.items():
        out[f"{k}_{tag}"] = expit(np.mean(v, axis=0))
    return out


def neural(tr, te):
    prep = G.logreg_factory()[:-1].fit(tr[F])
    X, Z, y = prep.transform(tr[F]), prep.transform(te[F]), tr["home_win"].to_numpy(int)
    return expit(np.mean([logit(MLPClassifier((8,), activation="tanh", solver="lbfgs", alpha=30.0, max_iter=500, random_state=s).fit(X, y).predict_proba(Z)[:, 1]) for s in range(10)], axis=0))


def base_season(s):
    d = D["df"]
    m = qb2.fit(d[d["season"] < s], s, offset=True)
    te = d[(d["season"] == s) & (d["tie"] == 0)]
    return pd.DataFrame({"game_id": te["game_id"].to_numpy(), "season": s, "week": te["week"].to_numpy(), "y": te["home_win"].to_numpy(float), "N1h": m.predict(te).to_numpy(),
                         "margin_head": G.margin_to_win_prob(m.margin(te).to_numpy(), np.full(len(te), m.margin_sd))})


def one_season(s):
    d, base = D["df"][D["df"]["tie"] == 0], D["base"]
    tr, te = d[d["season"] < s], d[d["season"] == s]
    out = {"game_id": te["game_id"].to_numpy()}
    v2 = lambda x: x.assign(qb_exp_value_diff=x["v2_exp"], qb_change_diff=x["v2_change"])  # noqa: E731
    out[PRIMARY] = linear(v2(tr), v2(te), s, F)
    for k, cols in ADD.items():
        out[k] = linear(tr, te, s, F + cols)
    out["last_10_seasons"] = linear(tr[tr["season"] >= s - 10], te, s, F)
    out["bayes_logit"] = bayes(tr, te, s)
    out["neural_net"] = neural(tr, te)
    old = base[base["season"] < s]
    lo, now = logit(old["N1h"]), logit(base.loc[base["season"] == s].set_index("game_id")["N1h"].reindex(te["game_id"]))
    out["platt"] = LogisticRegression(C=1e6).fit(lo[:, None], old["y"]).predict_proba(now[:, None])[:, 1]
    out["isotonic"] = np.clip(IsotonicRegression(out_of_bounds="clip").fit(lo, old["y"]).predict(now), 0.02, 0.98)
    rows = tr.set_index("game_id").reindex(old["game_id"]).reset_index()
    out |= boosters(rows, te, lo, now, "added") | boosters(tr, te, None, None, "alone")
    return pd.DataFrame(out)


def predict(df: pd.DataFrame) -> pd.DataFrame:
    D["df"] = df
    with ProcessPoolExecutor(4) as ex:
        D["base"] = pd.concat(ex.map(base_season, range(FIRST_BASE, SCORED[-1] + 1)), ignore_index=True)
    with ProcessPoolExecutor(4) as ex:                                          # started after the base exists, so the workers have it
        P = pd.concat(ex.map(one_season, reversed(SCORED)), ignore_index=True)
    P = D["base"][D["base"]["season"] >= SCORED[0]].merge(P, on="game_id", validate="1:1").sort_values(["season", "week", "game_id"], kind="stable").reset_index(drop=True)
    P["average"] = expit(np.mean([logit(P[c]) for c in AVERAGE], axis=0))
    P["stack"] = P["N1h"]
    for s in SCORED[2:]:
        a, b = P["season"] < s, P["season"] == s
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05)).fit(np.column_stack([logit(P.loc[a, c]) for c in STACK]), P.loc[a, "y"])
        P.loc[b, "stack"] = m.predict_proba(np.column_stack([logit(P.loc[b, c]) for c in STACK]))[:, 1]
    return P


# ------------------------------------------------------------------ the verdict
def block(y, p) -> dict:
    k, n = int(((p > 0.5) == (y == 1)).sum()), len(y)
    return {"games": n, "accuracy": k / n, "ci95": list(clopper_pearson(k, n, 0.025, 0.025)), "logloss": float(logloss_per_game(y, p).mean()), "brier": float(brier_per_game(y, p).mean())}


def report(P: pd.DataFrame, reference: str, primary: str | None, others: list[str], need: int, forward_from: int) -> dict:
    y, season = P["y"].to_numpy(), P["season"].to_numpy()
    g = np.array([f"{a}-{b}" for a, b in zip(season, P["week"])])
    ll = {k: logloss_per_game(y, P[k].to_numpy(float)) for k in [reference, *([primary] if primary else []), *others]}
    right = {k: ((P[k].to_numpy(float) > 0.5) == (y == 1)).astype(float) for k in ll}
    years = [int(s) for s in np.unique(season)]
    fam = analyze_family({k: ll[k] - ll[reference] for k in others}, g, n_boot=N_BOOT, seed=SEED).to_frame()
    out = {"reference": reference, "models": {}, "adopted": []}
    for k in ll:
        p = P[k].to_numpy(float)
        b = block(y, p) | {"calibration": calibration_slope_intercept(y, p), "ece": float(expected_calibration_error(y, p))}
        b["periods"] = {n: block(y[m], p[m]) for n, m in (("2009-2015", season <= 2015), ("2016-2021", season >= 2016)) if m.any()}
        if k != reference:
            d = ll[k] - ll[reference]
            per = {s: float(d[season == s].mean()) for s in years}
            better = sum(v < 0 for v in per.values())
            upper = float(np.quantile(bootstrap_means(d, g, N_BOOT, SEED), 0.95)) if k == primary else float(fam.loc[k, "ci_sim_high"])
            b |= {"minus_reference": mean_ci(d, g, n_boot=N_BOOT, level=0.95, seed=SEED), "accuracy_minus_reference": mean_ci(right[k] - right[reference], g, n_boot=N_BOOT, level=0.95, seed=SEED),
                  "per_season": per, "seasons_better": better, "upper_bound_for_the_rule": upper, "meets_the_rule": bool(upper < 0 and better >= need)}
            if b["meets_the_rule"]:
                out["adopted"].append(k)
        out["models"][k] = b
    picks, diff = {}, np.zeros(len(P))                                          # would choosing the best so far, season after season, have helped?
    for s in years:
        if s >= forward_from:
            picks[s] = min(ll, key=lambda k: ll[k][season < s].mean())
            diff[season == s] = (ll[picks[s]] - ll[reference])[season == s]
    m = season >= forward_from
    out["season_forward_choice"] = {"picks": picks, "minus_reference": mean_ci(diff[m], g[m], n_boot=N_BOOT, level=0.95, seed=SEED)}
    return out


def show(r: dict) -> None:
    for k, b in sorted(r["models"].items(), key=lambda kv: kv[1]["logloss"]):
        d = b.get("minus_reference")
        print(f"{k:18s} acc {b['accuracy']:.4f} ll {b['logloss']:.5f} brier {b['brier']:.5f} slope {b['calibration']['slope']:.2f} ece {b['ece']:.3f}"
              + (f"  diff {d['value']:+.5f} ({d['ci_low']:+.5f}, {d['ci_high']:+.5f}) upper {b['upper_bound_for_the_rule']:+.5f} better {b['seasons_better']}/{len(b['per_season'])} {'ADOPT' if b['meets_the_rule'] else ''}" if d else "  reference")
              + "  " + " ".join(f"{n}: {x['accuracy']:.4f}/{x['logloss']:.4f}" for n, x in b["periods"].items()))
    print("adopted:", r["adopted"], "| season-forward:", json.dumps(r["season_forward_choice"]))


def main(rehearse: bool) -> None:
    cfg, p2, p3 = load_config(), load_phase2_config(), load_phase3_config()
    cache = ROOT / "data" / "round6_inputs.pkl"                                   # for repeated rehearsals only; the real run always builds its inputs itself
    df = pd.read_pickle(cache) if rehearse and cache.exists() else frame(cfg, p2, SCORED[-1])
    df.to_pickle(cache)
    print("inputs missing 2009-2021:", df[df["season"] >= 2009][["v2_exp", "v2_change", *sum(ADD.values(), [])]].isna().mean().round(3).to_dict())
    d = df[df["season"].between(2009, 2021)]
    print("correlation of the new quarterback terms with the old:", round(d["v2_exp"].corr(d["qb_exp_value_diff"]), 3), round(d["v2_change"].corr(d["qb_change_diff"]), 3))
    if rehearse:
        rng = np.random.default_rng(1)
        for _, idx in df[df["tie"] == 0].groupby("season").groups.items():
            j = rng.permutation(np.asarray(idx))
            df.loc[idx, ["home_win", "margin"]] = df.loc[j, ["home_win", "margin"]].to_numpy()
        P = predict(df)
        assert np.isfinite(P[[PRIMARY, *SECONDARY]].to_numpy(float)).all() and len(P) == P["game_id"].nunique()
        r = report(P, "N1h", PRIMARY, SECONDARY, 9, 2011)
        print("REHEARSAL, shuffled results: nothing below says anything about a model")
        show(r)
        return
    saved = pd.read_csv(HERE.parent / "confirm" / "n1_confirm_per_game.csv.gz").set_index("game_id")["N1h"]
    P0 = pd.concat([base_season_of(df, s) for s in (2016, 2021)]).set_index("game_id")["N1h"]
    gap = float((P0 - saved.reindex(P0.index)).abs().max())
    print("largest difference to the saved 2016 and 2021 predictions of N1h:", gap)
    if not gap < 1e-6:
        raise SystemExit("VOID: the reference model does not reproduce its saved predictions; nothing was opened")
    why = "round 6 (docs/research/PREREG_ROUND6_2026-12-31.md): one primary and 16 secondary football-only variants against N1h on the development seasons 2009-2021"
    confirm = S.authorize(cfg, p2, p3, "confirm", comparison=ID, reason=why)       # first: this one needs a fully committed window log
    tune = S.authorize(cfg, p2, p3, "tune", reason=why)
    assert sorted([*tune.seasons, *confirm.seasons]) == list(SCORED)
    P = predict(df)
    r = report(P, "N1h", PRIMARY, SECONDARY, 9, 2011)
    run_id = uuid.uuid4().hex[:12]
    P.to_csv(HERE / "round6_per_game.csv.gz", index=False, float_format="%.8f")
    (HERE / "round6.json").write_text(json.dumps({"run_id": run_id, "label": "2009-2021, development seasons used before; 17 variants", **r}, indent=1, default=float) + "\n")
    S.record_completed(cfg, p3, window="confirm", comparison=ID, run_id=run_id)
    show(r)


def base_season_of(df, s):
    D["df"] = df
    return base_season(s)


if __name__ == "__main__":
    main("--rehearse" in sys.argv)
