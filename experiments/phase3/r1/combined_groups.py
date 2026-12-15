"""R1 (pre-registered in docs/research/PREREG_R1_COMBINED_2026-12-15.md before this script existed): do F1 (score-margin ridge) and F9 (QB expected
value) combine? Family K = 2: C1 joint fit (B0 + both groups), C2 zero-parameter logit blend of B0+F1 and B0+F9. Primary comparator: B0+F1 (the frozen
shadow candidate). Tune 2009-2015 only; frames are built through 2015, so no later season is loaded.

Checks (not candidates): B0, B0+F1 and B0+F9 walked from the same frames must reproduce the saved Phase 2 run files to 1e-9, else the run is void.
Run: PYTHONPATH=. python experiments/phase3/r1/combined_groups.py
"""
import glob
import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from nflpred.config import load_config
from nflpred.evaluation import phase2_suite as P2S
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation import phase3_suite as P3S
from nflpred.evaluation import qb_study as QS
from nflpred.evaluation import rating_study as RS
from nflpred.evaluation import straight_up as SU
from nflpred.evaluation.bootstrap import bootstrap_means, mean_ci
from nflpred.evaluation.calibration import calibration_slope_intercept
from nflpred.evaluation.metrics import brier_per_game, logloss_per_game
from nflpred.evaluation.multiplicity import season_improvement_share
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.models import game_model as G
from nflpred.phase3_config import load_phase3_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SAVED = {"B0": "*_B0-tune-final_*.csv.gz", "B0+F1": "*_B0+F1_score_ridge-tune-final_*.csv.gz", "B0+F9": "*_B0+F9_qb_expected_value-tune-final_*.csv.gz"}
N_BOOT, SEED = 4000, 20261215


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def main() -> dict:
    cfg = load_config()
    p2, p3 = load_phase2_config(cfg.paths.root / "config" / "phase2.toml"), load_phase3_config()
    tok = S.authorize(cfg, p2, p3, "tune", reason="R1 (pre-registered): F1 score ridge + F9 QB expected value combined; K = 2 candidates "
                                                    "(joint fit, logit blend) against the frozen shadow B0+F1; tune 2009-2015 only")
    assert tok is not None
    run_id = uuid.uuid4().hex[:12]
    dg, tg = RS.load_inputs(cfg)
    qg, inj = QS.load_qb_inputs(cfg)
    family = ("F1_score_ridge", "F9_qb_expected_value")
    fn = P2S.make_frame_fn(cfg, p2, dg, tg, family, last_season=2015, qb_game=qg, injuries=inj)
    df, fhash = fn("final", PHASE1_RULE)
    assert int(df["season"].max()) <= 2015
    specs = {"B0": G.b0(), "B0+F1": G.with_groups("score_ridge"), "B0+F9": G.with_groups("qb_expected_value"),
             "C1 joint B0+F1+F9": G.with_groups("score_ridge", "qb_expected_value")}
    w = P2S.walk_models(df, specs, "tune", cfg, p2, "R1 (pre-registered) combined F1+F9 on the tune window", regression=False)
    preds = {k: v.sort_values("game_id").reset_index(drop=True) for k, v in w.cls.items()}
    ids = preds["B0"]["game_id"].to_numpy()
    for k, v in preds.items():
        assert (v["game_id"].to_numpy() == ids).all(), k
    repro = {}
    for k, pat in SAVED.items():
        f = sorted(glob.glob(str(ROOT / "data" / "runs" / "phase2" / pat)))
        assert len(f) == 1, (k, f)
        saved = pd.read_csv(f[0]).sort_values("game_id").reset_index(drop=True)
        assert (saved["game_id"].to_numpy() == ids).all(), k
        repro[k] = float(np.max(np.abs(saved["p"].to_numpy(float) - preds[k]["p"].to_numpy(float))))
    if max(repro.values()) > 1e-9:
        raise SystemExit(f"VOID: the reference walks do not reproduce the saved Phase 2 files: {repro}")
    p_blend = 1 / (1 + np.exp(-(0.5 * _logit(preds["B0+F1"]["p"]) + 0.5 * _logit(preds["B0+F9"]["p"]))))
    probs = {k: preds[k]["p"].to_numpy(float) for k in preds} | {"C2 blend logit(F1,F9)": p_blend}
    y = preds["B0"]["y"].to_numpy(float)
    season = preds["B0"]["season"].to_numpy()
    groups = np.array([f"{a}-{b}" for a, b in zip(season, preds["B0"]["week"])])
    ll = {k: logloss_per_game(y, p) for k, p in probs.items()}
    out = {"run_id": run_id, "frame_hash": fhash, "n_games": int(len(y)), "reproduction_max_abs_diff": repro, "models": {}}
    raw_p = {}
    for k, p in probs.items():
        cr = SU.model_pick_credit(y.astype(bool), p)
        vs_f1 = ll[k] - ll["B0+F1"]
        vs_b0 = ll[k] - ll["B0"]
        boots = bootstrap_means(vs_f1, groups, N_BOOT, SEED)
        per_season = {int(s): float(vs_f1[season == s].mean()) for s in sorted(set(season.tolist()))}
        out["models"][k] = {
            "logloss": float(ll[k].mean()), "accuracy": float(cr.mean()), "brier": float(brier_per_game(y, p).mean()),
            "calibration": calibration_slope_intercept(y, p),
            "minus_F1_logloss": mean_ci(vs_f1, groups, n_boot=N_BOOT, level=0.95, seed=SEED),
            "minus_B0_logloss": mean_ci(vs_b0, groups, n_boot=N_BOOT, level=0.95, seed=SEED + 1),
            "minus_F1_per_season": per_season, "seasons_better_than_F1": int(sum(v < 0 for v in per_season.values())),
            "season_share_better_than_F1": float(season_improvement_share(vs_f1, season)) if k != "B0+F1" else None,
            "one_sided_p_vs_F1": float(np.mean(boots >= 0)) if k != "B0+F1" else None,
        }
        raw_p[k] = out["models"][k]["one_sided_p_vs_F1"]
    cands = ["C1 joint B0+F1+F9", "C2 blend logit(F1,F9)"]
    ps = sorted((raw_p[c], c) for c in cands)
    holm, running = {}, 0.0
    for i, (pv, c) in enumerate(ps):
        running = max(running, min(1.0, (len(ps) - i) * pv))
        holm[c] = running
    for c in cands:
        m = out["models"][c]
        m["holm_p_vs_F1"] = holm[c]
        m["promising"] = bool(holm[c] < 0.05 and m["seasons_better_than_F1"] >= 5)
    out["decision"] = {"promising": [c for c in cands if out["models"][c]["promising"]],
                       "rule": "Holm-adjusted one-sided p vs B0+F1 < 0.05 AND better than B0+F1 in >= 5 of 7 seasons (pre-registered)"}
    before = P3S.total_variants(cfg)
    P3S.log_variants(cfg, {"kind": "r1_combined_groups", "stage": "r1", "n_variants": 2, "cumulative_before": before, "windows": ["tune"],
                           "note": "R1 pre-registered: C1 joint B0+F1+F9 and C2 logit blend; B0, B0+F1, B0+F9 re-walked only to check reproduction (0 new)",
                           "run_id": run_id})
    out["variants_cumulative_after"] = before + 2
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / "combined_groups.json").write_text(json.dumps(out, indent=1, default=float))
    pd.DataFrame({"game_id": ids, "season": season, "y": y, **{k: v for k, v in probs.items()}}).to_csv(HERE / "combined_groups_per_game.csv.gz", index=False)
    S.record_completed(cfg, p3, window="tune", comparison=None, run_id=run_id)
    return out


if __name__ == "__main__":
    o = main()
    print("run", o["run_id"], "repro", o["reproduction_max_abs_diff"])
    for k, m in o["models"].items():
        a, b = m["minus_F1_logloss"], m["minus_B0_logloss"]
        print(f"{k:24s} ll {m['logloss']:.4f} acc {m['accuracy']:.4f} | vs F1 {a['value']:+.4f} ({a['ci_low']:+.4f},{a['ci_high']:+.4f}) "
              f"seasons {m['seasons_better_than_F1']} p1 {m['one_sided_p_vs_F1']} holm {m.get('holm_p_vs_F1')} | vs B0 {b['value']:+.4f} ({b['ci_low']:+.4f},{b['ci_high']:+.4f})")
    print("decision", o["decision"])
