"""The one registered test of the frozen model N1 on 2016-2021. Rules: docs/research/PREREG_N1_2016_2021_2026-12-31.md. Run once.

    PYTHONPATH=. python experiments/phase3/confirm/n1_confirm.py --rehearse     # the same code on 2009-2015: must reproduce the saved predictions; opens nothing
    PYTHONPATH=. python experiments/phase3/confirm/n1_confirm.py
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.settings import load_data_cfg
from nflpred.evaluation import market as MK
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation.bootstrap import bootstrap_means, mean_ci
from nflpred.evaluation.calibration import calibration_slope_intercept
from nflpred.evaluation.metrics import brier_per_game, expected_calibration_error, logloss_per_game
from nflpred.evaluation.straight_up import clopper_pearson
from nflpred.features import labels, pit
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.models import game_model as G
from nflpred.models import qb2
from nflpred.phase3_config import load_phase3_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ID = "N1_vs_B0_2016_2021"
BANDS = ((0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 0.8), (0.8, 1.01))
N_BOOT, SEED, QB_CHANGE = 4000, 20261231, 0.4475
MODELS = ["N1", "B0", "N1h", "C1", "B0+F1", "original_elo"]
ELO_FILE = ROOT / "data" / "runs" / "20261209T182005Z_v0_elo_logreg-official_dev_064959c5.csv.gz"


def frame(cfg, p2, last: int) -> pd.DataFrame:
    """N1's inputs for every game up to `last`; nothing later is even loaded."""
    pg = PregameData(cfg, load_data_cfg(cfg))
    dg, tg, qg = pg.table("dim_game"), pg.table("team_game"), pg.table("qb_game")
    dg = dg[dg["season"].astype(int) <= last]
    keep = lambda t: t[t["game_id"].isin(dg["game_id"])]  # noqa: E731
    st, rows = pg.injuries_asof("final")
    ctx = pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, team_game=keep(tg), qb_game=keep(qg), injuries=(keep(st), keep(rows)))
    return labels.attach_labels(qb2.build_frame(ctx, None), dg)


def predict(df: pd.DataFrame, seasons) -> pd.DataFrame:
    d = df[df["tie"] == 0]
    specs = {"B0": G.b0(), "B0+F1": G.with_groups("score_ridge"), "C1": G.with_groups("score_ridge", "qb_expected_value")}
    parts = []
    for s in seasons:
        tr, te = d[d["season"] < s], d[d["season"] == s]
        row = {"game_id": te["game_id"].to_numpy(), "season": s, "week": te["week"].to_numpy(), "y": te["home_win"].to_numpy(float), "margin": te["margin"].to_numpy(float),
               "div_game": te["div_game"].to_numpy(float), "is_playoff": te["is_playoff"].to_numpy(float), "qb_change_diff": te["qb_change_diff"].to_numpy(float)}
        for k, sp in specs.items():
            f = list(sp.features)
            row[k] = sp.classifier().build().fit(tr[f], tr["home_win"]).predict_proba(te[f])[:, 1]
        m = qb2.fit(df[df["season"] < s], s, offset=False)
        row["N1"], row["N1_margin"] = m.predict(te).to_numpy(), m.margin(te).to_numpy()
        row["N1h"] = qb2.fit(df[df["season"] < s], s, offset=True).predict(te).to_numpy()
        parts.append(pd.DataFrame(row))
    P = pd.concat(parts, ignore_index=True)
    P["original_elo"] = pd.read_csv(ELO_FILE).set_index("game_id")["p"].reindex(P["game_id"]).to_numpy()
    return P


def block(y, p) -> dict:
    k, n = int(((p > 0.5) == (y == 1)).sum()), len(y)
    return {"games": n, "correct": k, "accuracy": k / n, "ci95": list(clopper_pearson(k, n, 0.025, 0.025)), "logloss": float(logloss_per_game(y, p).mean()), "brier": float(brier_per_game(y, p).mean())}


def report(P: pd.DataFrame, seasons) -> dict:
    y, season = P["y"].to_numpy(), P["season"].to_numpy()
    g = np.array([f"{a}-{b}" for a, b in zip(season, P["week"])])
    priced = P["market"].notna().to_numpy()
    fav = np.where(P["spread"] != 0, np.sign(P["spread"]), np.where(P["market"] > 0.5, 1, np.where(P["market"] < 0.5, -1, 0)))       # the favorite: by the spread, by the prices if the spread is 0
    q_change = np.abs(np.nan_to_num(P["qb_change_diff"].to_numpy(float))) > QB_CHANGE
    splits = {"playoffs": P["is_playoff"] == 1, "regular season": P["is_playoff"] == 0, "division games": P["div_game"] == 1, "other games": P["div_game"] == 0,
              "large quarterback change": q_change, "no large quarterback change": ~q_change}
    out = {"models": {}, "splits": {}, "paired": {}}
    for k in MODELS + ["market"]:
        m = priced if k == "market" else P[k].notna().to_numpy()
        yy, p = y[m], P[k].to_numpy(float)[m]
        b = block(yy, p) | {"calibration": calibration_slope_intercept(yy, p), "ece": float(expected_calibration_error(yy, p))}
        b["by_season"] = {int(s): block(yy[season[m] == s], p[season[m] == s]) for s in seasons}
        c = np.maximum(p, 1 - p)
        b["by_confidence"] = [{"from": lo, "to": min(hi, 1.0), **block(yy[q], p[q]), "mean_confidence": float(c[q].mean())} for lo, hi in BANDS if (q := (c >= lo) & (c < hi)).any()]
        out["models"][k] = b
        out["splits"][k] = {n: block(y[z & m], P[k].to_numpy(float)[z & m]) for n, z in ((n, np.asarray(z)) for n, z in splits.items())}
    f = fav != 0
    k = int(((fav > 0) == (y == 1))[f].sum())
    out["favorite"] = {"games": int(f.sum()), "correct": k, "accuracy": k / int(f.sum()), "ci95": list(clopper_pearson(k, int(f.sum()), 0.025, 0.025)),
                       "by_season": {int(s): float(((fav > 0) == (y == 1))[f & (season == s)].mean()) for s in seasons}}
    agree = (P["N1"] > 0.5).to_numpy() == (fav > 0)
    n1_right = ((P["N1"] > 0.5) == (y == 1)).to_numpy()
    out["n1_against_favorite"] = {"same pick": {"games": int((agree & f).sum()), "accuracy": float(n1_right[agree & f].mean())},
                                  "picks the underdog": {"games": int((~agree & f).sum()), "accuracy": float(n1_right[~agree & f].mean())}}
    out["always_home"] = {"games": len(y), "accuracy": float(y.mean())}
    e = P["margin"] - P["N1_margin"]
    out["n1_margin"] = {"mean_absolute_error": float(e.abs().mean()), "root_mean_square_error": float(np.sqrt((e ** 2).mean()))}
    ll = lambda k: logloss_per_game(y, P[k].to_numpy(float))  # noqa: E731
    right = lambda k: ((P[k].to_numpy(float) > 0.5) == (y == 1)).astype(float)  # noqa: E731
    for a, b in [("N1", "B0"), ("N1", "original_elo"), ("N1h", "N1"), ("N1", "C1"), ("C1", "B0"), ("B0+F1", "B0"), ("N1", "market"), ("B0", "market")]:
        m = priced if b == "market" else P[b].notna().to_numpy()
        dl, da = np.where(m, ll(a) - logloss_per_game(y, np.where(m, P[b], 0.5)), 0.0), right(a) - right(b)
        out["paired"][f"{a} - {b}"] = {"games": int(m.sum()), "logloss": mean_ci(dl[m], g[m], n_boot=N_BOOT, level=0.95, seed=SEED), "accuracy": mean_ci(da[m], g[m], n_boot=N_BOOT, level=0.95, seed=SEED)}
    d = ll("N1") - ll("B0")
    per = {int(s): float(d[season == s].mean()) for s in seasons}
    upper = float(np.quantile(bootstrap_means(d, g, N_BOOT, SEED), 0.95))
    better = sum(v < 0 for v in per.values())
    verdict = "not supported" if d.mean() >= 0 else "confirmed" if upper < 0 and better >= 4 else "same direction, not confirmed"
    out["primary"] = {"n1_minus_b0_logloss": float(d.mean()), "one_sided_95_upper": upper, "per_season": per, "seasons_better": better, "verdict": verdict}
    return out


def main(rehearse: bool) -> None:
    cfg, p2, p3 = load_config(), load_phase2_config(), load_phase3_config()
    seasons = tuple(p2.seasons("tune" if rehearse else "confirm"))
    df = frame(cfg, p2, seasons[-1])                                                                                                     # everything is built before the window is opened
    old = pd.read_csv(HERE.parent / "round4" / "round5_per_game.csv.gz").set_index("game_id")
    again = predict(df[df["season"] <= 2015], range(2009, 2016)).set_index("game_id").loc[old.index]
    diff = {k: float((old[k] - again[k]).abs().max()) for k in ("N1", "B0", "C1")}
    print("largest difference to the saved 2009-2015 predictions", diff)
    if max(diff.values()) > 1e-6:
        raise SystemExit("VOID: the saved predictions are not reproduced; nothing was opened")
    if rehearse:
        P = predict(df, seasons)
        P["market"], P["spread"] = np.nan, np.where(P["N1"] > 0.5, 1.0, -1.0)                                                            # stand-ins: the rehearsal reads no betting lines
        P.loc[P.index[::2], "market"] = 0.6
        r = report(P, seasons)
        print(json.dumps({"rehearsal, figures already known": {k: (round(v["accuracy"], 4), round(v["logloss"], 4)) for k, v in r["models"].items()}, "primary": r["primary"]}, indent=1))
        return
    tok = S.authorize(cfg, p2, p3, "confirm", comparison=ID, reason="owner's mission of 2026-12-31: 'Investigate all available seasons, including the missing 2016-2023 period'; one registered test of the "
                                                                    "frozen N1 (docs/research/PREREG_N1_2016_2021_2026-12-31.md)")
    P = predict(df, tok.seasons)
    lines = MK.market_forecasts(MK.load_market(cfg, tok, comparison=ID)).set_index("game_id").reindex(P["game_id"])
    P["market"], P["spread"] = lines["p_home"].to_numpy(), lines["mu_m"].to_numpy()
    run_id = uuid.uuid4().hex[:12]
    out = {"run_id": run_id, "label": "2016-2021, one registered test of the frozen N1; earlier exposure in docs/research/SEASON_POLICY_2026-12-31.md", **report(P, tok.seasons)}
    P.to_csv(HERE / "n1_confirm_per_game.csv.gz", index=False, float_format="%.8f")
    (HERE / "n1_confirm.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    S.record_completed(cfg, p3, window="confirm", comparison=ID, run_id=run_id)
    print(json.dumps({k: {"accuracy": round(v["accuracy"], 4), "ci95": [round(x, 4) for x in v["ci95"]], "logloss": round(v["logloss"], 4), "brier": round(v["brier"], 4), "games": v["games"],
                          "seasons": {s: round(b["accuracy"], 3) for s, b in v["by_season"].items()}} for k, v in out["models"].items()}, indent=0))
    print(json.dumps({k: out[k] for k in ("primary", "paired", "favorite", "n1_against_favorite", "always_home", "n1_margin")}, indent=0, default=float))


if __name__ == "__main__":
    main("--rehearse" in sys.argv)
