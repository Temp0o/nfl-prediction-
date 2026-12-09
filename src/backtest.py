"""Walk-forward backtest: for each season S, train on seasons < S, predict S blind.

Dev window (used for tuning):  2010-2019
Holdout (score once at the end): 2020-latest
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
P = Path(__file__).resolve().parent.parent / "data" / "processed"

BASE = ["elo_diff", "rest_diff", "neutral_site", "is_playoff", "div_game", "indoor",
        "home_qb_changed", "away_qb_changed"]
FORM = [c for c in pd.read_csv(P / "features.csv", nrows=1).columns if c.startswith("d_") and ("_ew" in c)]
QB = ["qb_diff", "qb_exp_diff", "elo_qb_diff"]
INJ = ["d_inj_out", "d_inj_out_qb", "d_inj_out_skill", "d_inj_out_ol"]
MARKET = ["market_margin"]

FEATURE_SETS = {
    "elo":        BASE,
    "elo+qb":     BASE + QB,
    "elo+form":   BASE + FORM,
    "elo+form+inj": BASE + FORM + INJ,
    "market":     MARKET + ["neutral_site"],
    "elo+qb+market": BASE + QB + MARKET,
    "all":        BASE + QB + FORM + INJ + MARKET,
}


def lr(C=0.05):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000))


def hgb(**kw):
    p = dict(max_depth=3, learning_rate=0.03, max_iter=250, min_samples_leaf=60,
             l2_regularization=5.0, random_state=0)
    p.update(kw)
    return HistGradientBoostingClassifier(**p)


def walk_forward(df, feats, make_model, seasons):
    out = []
    for s in seasons:
        tr = df[(df.season < s) & (df.tie == 0)]
        te = df[(df.season == s) & (df.tie == 0)]
        m = make_model()
        m.fit(tr[feats], tr["home_win"])
        out.append(pd.DataFrame({"game_id": te.game_id.values, "season": s,
                                 "y": te.home_win.values, "p": m.predict_proba(te[feats])[:, 1]}))
    return pd.concat(out)


def score(r):
    pred = (r.p > 0.5).astype(int)
    return {"n": len(r), "acc": accuracy_score(r.y, pred),
            "logloss": log_loss(r.y, r.p.clip(1e-4, 1 - 1e-4)), "brier": brier_score_loss(r.y, r.p)}


def load():
    df = pd.read_csv(P / "features.csv", parse_dates=["gameday"])
    return df


def baselines(df, seasons):
    t = df[(df.season.isin(seasons)) & (df.tie == 0)]
    rows = {
        "always home": ((t.home_win * 0 + 1), t),
        "elo only": ((t.elo_diff > 0).astype(int), t),
        "vegas spread": ((t.spread_line >= 0).astype(int), t),
    }
    return {k: accuracy_score(d.home_win, v) for k, (v, d) in rows.items()}


if __name__ == "__main__":
    window = sys.argv[1] if len(sys.argv) > 1 else "dev"
    df = load()
    seasons = list(range(2010, 2020)) if window == "dev" else list(range(2020, int(df.season.max()) + 1))
    print(f"== {window.upper()} window {seasons[0]}-{seasons[-1]} ==")
    for k, v in baselines(df, seasons).items():
        print(f"  baseline {k:14s} acc={v:.4f}")
    for name, feats in FEATURE_SETS.items():
        for mname, mk in (("logreg", lr), ("hgb", hgb)):
            r = walk_forward(df, feats, mk, seasons)
            s = score(r)
            print(f"  {name:13s} {mname:6s} n={s['n']} acc={s['acc']:.4f} logloss={s['logloss']:.4f} brier={s['brier']:.4f}")
