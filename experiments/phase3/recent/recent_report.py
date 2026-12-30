"""The one descriptive report on 2024-2025 (D6), after the freeze of QB2. Contaminated window: selects nothing. See docs/research/FREEZE_QB2_2026-12-30.md.

    PYTHONPATH=. python experiments/phase3/recent/recent_report.py [--rehearse]     # --rehearse: the same code on 2014-2015, authorises and records nothing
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
from nflpred.evaluation.bootstrap import mean_ci
from nflpred.evaluation.calibration import calibration_slope_intercept
from nflpred.evaluation.metrics import brier_per_game, logloss_per_game
from nflpred.evaluation.straight_up import clopper_pearson
from nflpred.features import labels, pit
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.models import game_model as G
from nflpred.models import qb2
from nflpred.phase3_config import load_phase3_config

HERE = Path(__file__).resolve().parent
BANDS = ((0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 0.8), (0.8, 1.01))
N_BOOT, SEED = 4000, 20261230


def frames(cfg, p2, last: int):
    pg = PregameData(cfg, load_data_cfg(cfg))
    dg, tg, qg = pg.table("dim_game"), pg.table("team_game"), pg.table("qb_game")
    dg = dg[dg["season"].astype(int) <= last]
    keep = lambda t: t[t["game_id"].isin(dg["game_id"])]  # noqa: E731
    st, rows = pg.injuries_asof("final")
    depth = keep(pg.depth_asof("final")[1])

    def ctx():
        return pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, team_game=keep(tg), qb_game=keep(qg), injuries=(keep(st), keep(rows)))
    return labels.attach_labels(qb2.build_frame(ctx(), None), dg), labels.attach_labels(qb2.build_frame(ctx(), depth), dg)


def block(y, p) -> dict:
    k, n = int(((p > 0.5) == (y == 1)).sum()), len(y)
    lo, hi = clopper_pearson(k, n, 0.025, 0.025)
    return {"games": n, "correct": k, "accuracy": k / n, "ci95": [lo, hi], "logloss": float(logloss_per_game(y, p).mean()), "brier": float(brier_per_game(y, p).mean())}


def main(rehearse: bool) -> None:
    cfg, p2, p3 = load_config(), load_phase2_config(), load_phase3_config()
    seasons = (2014, 2015) if rehearse else tuple(p2.seasons("contaminated"))
    plain, chart = frames(cfg, p2, seasons[-1])                                     # built before the window is opened: a crash here costs nothing
    tok = SimpleNamespace(seasons=seasons) if rehearse else S.authorize_descriptive(
        cfg, p2, p3, reason="D6: the one descriptive report on 2024-2025 after the freeze of QB2 (docs/research/FREEZE_QB2_2026-12-30.md); owner's mission of 2026-12-30 asks for "
                            "performance on recent seasons; contaminated, selects nothing")
    specs = {"B0": G.b0(), "B0+F1": G.with_groups("score_ridge"), "C1": G.with_groups("score_ridge", "qb_expected_value")}
    parts = []
    for s in tok.seasons:
        d = plain[plain["tie"] == 0]
        tr, te = d[d["season"] < s], d[d["season"] == s]
        row = {"game_id": te["game_id"].to_numpy(), "season": s, "week": te["week"].to_numpy(), "y": te["home_win"].to_numpy(float)}
        for k, sp in specs.items():
            f = list(sp.features)
            row[k] = sp.classifier().build().fit(tr[f], tr["home_win"]).predict_proba(te[f])[:, 1]
        row["N1"] = qb2.fit(plain[plain["season"] < s], s, offset=False).predict(te).to_numpy()
        ch = chart.set_index("game_id", drop=False)
        row["QB2"] = qb2.fit(chart[chart["season"] < s], s, offset=True).predict(ch.loc[te["game_id"]]).to_numpy()
        parts.append(pd.DataFrame(row))
    P = pd.concat(parts, ignore_index=True)
    names = ["B0", "B0+F1", "C1", "N1", "QB2"]
    if rehearse:
        old = pd.read_csv(HERE.parent / "round4" / "round5_per_game.csv.gz").set_index("game_id").loc[P["game_id"]]
        print("rehearsal on 2014-2015: max difference to the saved round 5 predictions", {k: float(np.abs(old[k].to_numpy() - P[k].to_numpy()).max()) for k in ("B0", "C1", "N1")})
        return
    lines = MK.market_forecasts(MK.load_market(cfg, tok)).set_index("game_id").reindex(P["game_id"])
    P["market"], P["spread"] = lines["p_home"].to_numpy(), lines["mu_m"].to_numpy()
    y, g = P["y"].to_numpy(), (P["season"].astype(str) + "-" + P["week"].astype(str)).to_numpy()
    out = {"run_id": uuid.uuid4().hex[:12], "label": "CONTAMINATED 2024-2025, descriptive only (D6): selects nothing, supports no accuracy claim", "models": {}}
    has = P["market"].notna().to_numpy() & (P["market"] != 0.5).to_numpy()
    for k in names + ["market"]:
        m = has if k == "market" else np.ones(len(P), bool)
        p = P[k].to_numpy()
        b = block(y[m], p[m])
        b["calibration"] = calibration_slope_intercept(y[m], p[m])
        b["by_season"] = {int(s): block(y[m & (P["season"] == s)], p[m & (P["season"] == s)]) for s in tok.seasons}
        c = np.maximum(p, 1 - p)
        b["by_confidence"] = [{"from": lo, "to": min(hi, 1.0), **block(y[q], p[q]), "mean_confidence": float(c[q].mean())} for lo, hi in BANDS if (q := m & (c >= lo) & (c < hi)).any()]
        out["models"][k] = b
    ll = {k: logloss_per_game(y, np.where(has, P[k], 0.5)) for k in names + ["market"]}
    ok = {k: ((P[k].to_numpy() > 0.5) == (y == 1)).astype(float) for k in names + ["market"]}
    out["paired"] = {}
    for k in names[1:]:
        full = logloss_per_game(y, P[k]) - logloss_per_game(y, P["B0"])
        out["paired"][f"{k} - B0"] = {"logloss": mean_ci(full, g, n_boot=N_BOOT, level=0.95, seed=SEED), "accuracy": mean_ci(ok[k] - ok["B0"], g, n_boot=N_BOOT, level=0.95, seed=SEED)}
    for k in names:
        out["paired"][f"{k} - market"] = {"n": int(has.sum()), "logloss": mean_ci((ll[k] - ll["market"])[has], g[has], n_boot=N_BOOT, level=0.95, seed=SEED),
                                          "accuracy": mean_ci((ok[k] - ok["market"])[has], g[has], n_boot=N_BOOT, level=0.95, seed=SEED)}
    out["always_home"] = {"games": len(y), "accuracy": float(y.mean())}
    (HERE / "recent_report.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    P.to_csv(HERE / "recent_report_per_game.csv.gz", index=False, float_format="%.8f")
    S.record_completed(cfg, p3, window="contaminated", comparison=None, run_id=out["run_id"])
    print(json.dumps({k: {a: v[a] for a in ("games", "accuracy", "ci95", "logloss", "brier")} | {"seasons": {s: round(b["accuracy"], 4) for s, b in v["by_season"].items()}} for k, v in out["models"].items()}, indent=0))
    print(json.dumps(out["paired"], default=float), out["always_home"])


if __name__ == "__main__":
    main("--rehearse" in sys.argv)
