"""Round 6, market-informed models (Track B) and ensembles of market and football model (Track C), 2009-2021. Rules: docs/research/PREREG_ROUND6_2026-12-31.md. Run once, after round6.py.

    PYTHONPATH=. python experiments/phase3/round6/round6_market.py --rehearse  # invented lines and invented results
    PYTHONPATH=. python experiments/phase3/round6/round6_market.py
The betting lines are the last ones listed in the source file: near kickoff, from an unnamed bookmaker. Lines taken earlier in the week are less accurate; how much is not measured here.
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from nflpred.config import load_config
from nflpred.evaluation import market as MK
from nflpred.evaluation import phase3_splits as S
from nflpred.features.config import load_phase2_config
from nflpred.phase3_config import load_phase3_config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round6 import HERE, expit, logit, report, show  # noqa: E402

ID = "R6_market_2009_2021"
SIGMA = 13.86                                                                    # published spread-to-win constant, not fitted here
FIRST = 2011                                                                     # the fitted ones need two seasons behind them; all are compared on 2011-2021
REFERENCE = "market"
TRACK_B = ["spread_only", "recalibrated", "power_margin", "lines_average"]
TRACK_C = ["blend_10", "blend_25", "fitted_blend", "football_correction"]


def power(h, a) -> float:
    """The bookmaker's margin removed by a common exponent k: h^k + a^k = 1. Takes more from the longshot than the proportional rule does."""
    if not (np.isfinite(h) and np.isfinite(a)):
        return np.nan
    if h + a <= 1:
        return h / (h + a)
    k = brentq(lambda k: h ** k + a ** k - 1, 0.5, 5)
    return h ** k


def predict(P: pd.DataFrame, L: pd.DataFrame) -> pd.DataFrame:
    x = P[["game_id", "season", "week", "y", "N1h"]].merge(L, on="game_id", how="left", validate="1:1")
    spread = norm.cdf(x["spread_line"].to_numpy(float) / SIGMA)
    h, a = MK.american_to_prob(x["home_moneyline"]), MK.american_to_prob(x["away_moneyline"])
    money = h / (h + a)
    x["market"] = np.where(np.isfinite(money), money, spread)
    x["spread_only"] = np.where(np.isfinite(spread), spread, x["market"])
    x["power_margin"] = [power(i, j) for i, j in zip(h, a)]
    x["power_margin"] = x["power_margin"].fillna(x["market"])
    print("games", len(x), "without moneylines", int((~np.isfinite(money)).sum()), "without any line", int(x["market"].isna().sum()), "bookmaker margin by season",
          {int(s): round(float(np.nanmean((h + a)[x["season"] == s]) - 1), 4) for s in x["season"].unique()})
    x = x[x["market"].notna()].reset_index(drop=True)
    m, f = logit(x["market"]), logit(x["N1h"])
    x["lines_average"], x["blend_10"], x["blend_25"] = expit((m + logit(x["spread_only"])) / 2), expit(0.9 * m + 0.1 * f), expit(0.75 * m + 0.25 * f)
    weights = {}
    for k in ("recalibrated", "fitted_blend", "football_correction"):
        x[k] = np.nan
    for s in range(FIRST, 2022):
        tr, te = (x["season"] < s).to_numpy(), (x["season"] == s).to_numpy()
        y = x.loc[tr, "y"]
        x.loc[te, "recalibrated"] = LogisticRegression(C=1e6).fit(m[tr, None], y).predict_proba(m[te, None])[:, 1]
        two = np.column_stack([m, f])
        lr = LogisticRegression(C=1e6).fit(two[tr], y)
        x.loc[te, "fitted_blend"] = lr.predict_proba(two[te])[:, 1]
        weights[s] = [round(float(c), 3) for c in (*lr.coef_[0], lr.intercept_[0])]
        w = _one_weight(m[tr], f[tr] - m[tr], y.to_numpy())
        x.loc[te, "football_correction"] = expit(m[te] + w * (f - m)[te])
        weights[s].append(round(w, 3))
    print("season: [weight on market, weight on football model, constant, share of the football model in the one-weight version]", weights)
    return x[x["season"] >= FIRST].reset_index(drop=True), weights


def _one_weight(base, step, y) -> float:
    """logit = market + w (football - market), w between 0 and 1, by least log loss."""
    grid = np.linspace(0, 1, 201)
    z = base[None, :] + grid[:, None] * step[None, :]
    return float(grid[np.argmin((np.logaddexp(0, z) - z * y[None, :]).mean(axis=1))])


def main(rehearse: bool) -> None:
    cfg, p2, p3 = load_config(), load_phase2_config(), load_phase3_config()
    if rehearse:
        rng = np.random.default_rng(3)
        n = 3400
        z = rng.normal(0.2, 0.8, n)
        P = pd.DataFrame({"game_id": [f"g{i}" for i in range(n)], "season": np.sort(rng.integers(2009, 2022, n)), "week": rng.integers(1, 18, n), "y": (rng.random(n) < expit(z)).astype(float), "N1h": expit(z + rng.normal(0, 0.5, n))})
        q = np.clip(expit(z + rng.normal(0, 0.2, n)), 0.05, 0.95)
        price = lambda p: np.where(p > 0.5, -100 * p / (1 - p), 100 * (1 - p) / p)  # noqa: E731
        L = pd.DataFrame({"game_id": P["game_id"], "spread_line": norm.ppf(q) * SIGMA, "home_moneyline": price(np.minimum(q * 1.03, 0.97)), "away_moneyline": price(np.minimum((1 - q) * 1.03, 0.97))})
        L.loc[:50, ["home_moneyline", "away_moneyline"]] = np.nan
    else:
        P = pd.read_csv(HERE / "round6_per_game.csv.gz")
        why = "round 6 (docs/research/PREREG_ROUND6_2026-12-31.md): market-informed models and market/football blends against the plain betting line, development seasons 2009-2021"
        b = S.authorize(cfg, p2, p3, "confirm", comparison=ID, reason=why)          # first: this one needs a fully committed window log
        a = S.authorize(cfg, p2, p3, "tune", reason=why)
        L = pd.concat([MK.load_market(cfg, a), MK.load_market(cfg, b, comparison=ID)])[["game_id", "spread_line", "home_moneyline", "away_moneyline"]]
    X, weights = predict(P, L)
    rb = report(X, REFERENCE, None, TRACK_B + TRACK_C, 8, 2013)
    football = report(X, "N1h", None, [REFERENCE], 8, 2013)["models"][REFERENCE]
    show(rb)
    print("the market minus the football model on the same games:", json.dumps(football["minus_reference"]), json.dumps(football["accuracy_minus_reference"]))
    if rehearse:
        return
    run_id = uuid.uuid4().hex[:12]
    X.to_csv(HERE / "round6_market_per_game.csv.gz", index=False, float_format="%.8f")
    (HERE / "round6_market.json").write_text(json.dumps({"run_id": run_id, "label": "2011-2021, development seasons used before; 8 variants", "weights": weights, "market_minus_football": football, **rb}, indent=1, default=float) + "\n")
    S.record_completed(cfg, p3, window="confirm", comparison=ID, run_id=run_id)


if __name__ == "__main__":
    main("--rehearse" in sys.argv)
