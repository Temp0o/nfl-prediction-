"""The final retrospective test: one frozen model per track, 2022-2023, once. Rules: docs/research/PREREG_FINAL_2022_2023_2026-12-31.md.

    PYTHONPATH=. python experiments/phase3/validation/final_2022_2023.py --hashes     # the candidates' fingerprints, for config/phase3.toml
    PYTHONPATH=. python experiments/phase3/validation/final_2022_2023.py --rehearse   # the same code on 2020-2021, already known
    PYTHONPATH=. python experiments/phase3/validation/final_2022_2023.py
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "confirm"))
import n1_confirm as NC  # noqa: E402

from nflpred.config import load_config  # noqa: E402
from nflpred.evaluation import market as MK  # noqa: E402
from nflpred.evaluation import phase3_splits as S  # noqa: E402
from nflpred.evaluation.bootstrap import mean_ci  # noqa: E402
from nflpred.evaluation.calibration import calibration_slope_intercept  # noqa: E402
from nflpred.evaluation.metrics import expected_calibration_error, logloss_per_game  # noqa: E402
from nflpred.features.config import load_phase2_config  # noqa: E402
from nflpred.market import live as MARKET  # noqa: E402
from nflpred.phase3_config import load_phase3_config  # noqa: E402

ID = "FINAL_2022_2023"
RECIPE = ["models/qb2.py", "models/qb_plus.py", "models/game_model.py", "features/elo.py", "features/context.py", "features/ratings.py", "features/qb.py", "features/qb_change.py", "features/pit.py",
          "features/availability.py"]
ELO = ROOT / "data" / "runs" / "20261209T182006Z_v0_elo_logreg-official_validation_064959c5.csv.gz"
MODELS = ["N1h", "market", "B0", "original_elo", "N1"]
N_BOOT, SEED = 4000, 20261231


def hashes() -> dict[str, str]:
    a, b = hashlib.sha256(), hashlib.sha256()
    for f in RECIPE:
        a.update((ROOT / "nflpred" / f).read_bytes())
    a.update((ROOT / "config" / "phase2.toml").read_bytes())
    b.update(inspect.getsource(MARKET.forecast).encode() + str(MARKET.SPREAD_SD).encode() + (ROOT / "nflpred" / "evaluation" / "market.py").read_bytes())
    return {"N1h": a.hexdigest()[:12], "market-1": b.hexdigest()[:12]}


def report(P: pd.DataFrame) -> dict:
    y, season = P["y"].to_numpy(), P["season"].to_numpy()
    g = np.array([f"{a}-{b}" for a, b in zip(season, P["week"])])
    q = np.abs(np.nan_to_num(P["qb_change_diff"].to_numpy(float))) > NC.QB_CHANGE
    fav = np.where(P["spread"] != 0, np.sign(P["spread"]), np.where(P["market"] > 0.5, 1, -1))
    out = {"models": {}, "paired": {}, "always_home": float(y.mean()), "favorite": NC.block(y, np.where(fav > 0, 0.6, 0.4)) | {"logloss": None, "brier": None}}
    for k in MODELS:
        p = P[k].to_numpy(float)
        c = np.maximum(p, 1 - p)
        out["models"][k] = NC.block(y, p) | {"calibration": calibration_slope_intercept(y, p), "ece": float(expected_calibration_error(y, p)),
                                             "by_season": {int(s): NC.block(y[season == s], p[season == s]) for s in np.unique(season)},
                                             "by_confidence": [{"from": lo, "to": min(hi, 1.0), **NC.block(y[m], p[m]), "mean_confidence": float(c[m].mean())} for lo, hi in NC.BANDS if (m := (c >= lo) & (c < hi)).any()],
                                             "splits": {n: NC.block(y[m], p[m]) for n, m in {"playoffs": P["is_playoff"].to_numpy() == 1, "division games": P["div_game"].to_numpy() == 1, "large quarterback change": q, "no large quarterback change": ~q}.items()}}
    right = lambda k: ((P[k].to_numpy(float) > 0.5) == (y == 1)).astype(float)  # noqa: E731
    for a, b in [("N1h", "B0"), ("N1h", "original_elo"), ("N1h", "N1"), ("N1h", "market"), ("market", "B0")]:
        d = logloss_per_game(y, P[a].to_numpy(float)) - logloss_per_game(y, P[b].to_numpy(float))
        out["paired"][f"{a} - {b}"] = {"logloss": mean_ci(d, g, n_boot=N_BOOT, level=0.95, seed=SEED), "accuracy": mean_ci(right(a) - right(b), g, n_boot=N_BOOT, level=0.95, seed=SEED)}
    d = logloss_per_game(y, P["N1h"].to_numpy(float)) - logloss_per_game(y, P["B0"].to_numpy(float))
    lower = mean_ci(d, g, n_boot=N_BOOT, level=0.90, seed=SEED)["ci_low"]
    out["verdict"] = "withdraw: shown to be worse than B0" if lower > 0 else "keep: better than B0 here" if d.mean() < 0 else "keep, with a warning: worse than B0 here, but within chance"
    e = P["margin"] - P["N1h_margin"]
    out["margin_error"] = {"N1h": float(e.abs().mean()), "spread": float((P["margin"] - P["spread"]).abs().mean())}
    return out


def main(mode: str) -> None:
    ids = hashes()
    if mode == "--hashes":
        print(json.dumps([f"{k}:{v}" for k, v in ids.items()]))
        return
    cfg, p2, p3 = load_config(), load_phase2_config(), load_phase3_config()
    rehearse = mode == "--rehearse"
    seasons = (2020, 2021) if rehearse else tuple(p2.seasons("validation"))
    df = NC.frame(cfg, p2, seasons[-1])
    saved = pd.read_csv(HERE.parent / "confirm" / "n1_confirm_per_game.csv.gz").set_index("game_id")
    again = NC.predict(df[df["season"] <= 2021], (2021,)).set_index("game_id")
    gap = float((again["N1h"] - saved["N1h"].reindex(again.index)).abs().max())
    print("largest difference to the saved 2021 forecasts:", gap)
    if not gap < 1e-6:
        raise SystemExit("VOID: the frozen model does not reproduce its saved forecasts; nothing was opened")
    if rehearse:
        P = NC.predict(df, seasons)
        s = saved.reindex(P["game_id"])
        P["original_elo"], P["market"], P["spread"], P["N1h_margin"] = s["original_elo"].to_numpy(), s["market"].fillna(0.55).to_numpy(), s["spread"].to_numpy(), P["N1_margin"]
        r = report(P)
        assert r["models"]["N1h"]["games"] == len(P)
        print("REHEARSAL on seasons already known:", {k: round(v["logloss"], 4) for k, v in r["models"].items()}, r["verdict"])
        return
    registered = p3.raw["gates"]["validation_candidates"]
    if sorted(f"{k}:{v}" for k, v in ids.items()) != sorted(registered):
        raise SystemExit(f"the code differs from the registered candidates: {ids} against {registered}")
    tok = S.authorize(cfg, p2, p3, "validation", comparison=ID, candidates=tuple(ids.items()),
                      reason="owner's mission of 2026-12-31; final retrospective test of the frozen football-only and market-informed models (docs/research/PREREG_FINAL_2022_2023_2026-12-31.md)")
    P = NC.predict(df, tok.seasons)
    P["N1h_margin"] = P["N1_margin"]                                             # the two differ only in the intercept of the win probability
    P["original_elo"] = pd.read_csv(ELO).set_index("game_id")["p"].reindex(P["game_id"]).to_numpy()
    lines = MK.load_market(cfg, tok, comparison=ID, candidate=f"market-1:{ids['market-1']}").set_index("game_id").reindex(P["game_id"])
    f = MARKET.forecast(lines)
    P["market"], P["spread"], P["market_basis"] = f["p_home_win"].to_numpy(), lines["spread_line"].to_numpy(float), f["basis"].to_numpy()
    assert P[MODELS].notna().all().all(), P[MODELS].isna().sum()
    run_id = uuid.uuid4().hex[:12]
    r = {"run_id": run_id, "label": "2022-2023, frozen models, once; the original project's models had been scored there before (docs/research/SEASON_POLICY_2026-12-31.md)", "candidates": ids, **report(P)}
    P.to_csv(HERE / "final_2022_2023_per_game.csv.gz", index=False, float_format="%.8f")
    (HERE / "final_2022_2023.json").write_text(json.dumps(r, indent=1, default=float) + "\n")
    S.record_completed(cfg, p3, window="validation", comparison=ID, run_id=run_id)
    for k, b in r["models"].items():
        print(f"{k:13s} {b['games']} games, {b['accuracy']:.4f} ({b['ci95'][0]:.3f}-{b['ci95'][1]:.3f}), log loss {b['logloss']:.4f}, Brier {b['brier']:.4f}, slope {b['calibration']['slope']:.2f}, by season",
              {s: (round(x["accuracy"], 3), round(x["logloss"], 4)) for s, x in b["by_season"].items()})
    print(json.dumps({k: r[k] for k in ("verdict", "paired", "always_home", "favorite", "margin_error")}, indent=0, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
