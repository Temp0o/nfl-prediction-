"""Before/after comparison on ONE comparable sample: the tune window 2009-2015 (1,866 non-tie games), every model walk-forward.

Development data, looked at many times: NOT an out-of-sample result and NOT evidence for the 65% target. It answers "how far has the model moved
since the start, on the same games?", with paired intervals so that noise is visible.

Models (all already computed; nothing is fitted, selected or added to the variants count here):
- B0 classifier: Phase 2 walk-forward probabilities (data/runs/phase2/*_B0-tune-final_*.csv.gz). The frozen baseline.
- Phase 3 joint model, margin head: the S5 margin means (experiments/phase3/s5/tune_per_game.csv.gz); the pick is the sign of mu_m.
- B0+F1 score-margin ridge and B0+F9 QB expected value: the two best Phase 2 candidates (data/runs/phase2/*F1*/*F9* tune files). Neither was
  kept: neither passed the pre-declared simultaneous screen.
- Market favourite (benchmark only; capture time unknown, probably closing) and always-home.
- Legacy v0 references on the same games come from Phase 2's screening record (experiments/phase2/screening.md); their per-game files were not
  kept, so they enter as summary numbers only (no paired interval).

Run: PYTHONPATH=. python experiments/phase3/benchmarks/model_comparison_tune.py
"""
import glob
import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from nflpred.config import load_config
from nflpred.evaluation import market as MK
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation import straight_up as SU
from nflpred.evaluation.bootstrap import mean_ci
from nflpred.evaluation.calibration import normal_cdf
from nflpred.evaluation.metrics import logloss_per_game
from nflpred.features.config import load_phase2_config
from nflpred.phase3_config import load_phase3_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT / "data" / "runs" / "phase2"
V0_REFERENCES = {   # experiments/phase2/screening.md, "Reference benchmarks, tune window": same 1,866 games, walk-forward
    "v0_elo (legacy; its flags use the ACTUAL starter)": {"logloss": 0.6211, "accuracy": 0.6635},
    "v0_elo+qb (legacy; ACTUAL starter: an oracle no pregame model can have)": {"logloss": 0.6179, "accuracy": 0.6624},
    "v0-honest elo+qb (legacy QB code, carry-forward starter)": {"logloss": 0.6194, "accuracy": 0.6592},
}


def _one(pattern: str) -> pd.DataFrame:
    f = sorted(glob.glob(str(RUNS / pattern)))
    assert len(f) == 1, (pattern, f)
    return pd.read_csv(f[0])


def main() -> dict:
    cfg = load_config()
    p2, p3 = load_phase2_config(cfg.paths.root / "config" / "phase2.toml"), load_phase3_config()
    pg = pd.read_csv(ROOT / "experiments" / "phase3" / "s5" / "tune_per_game.csv.gz")
    files = {"B0 classifier (frozen baseline)": "*_B0-tune-final_*.csv.gz", "B0+F1 score-margin ridge (Phase 2 candidate, not kept)": "*_B0+F1_score_ridge-tune-final_*.csv.gz",
             "B0+F9 QB expected value (Phase 2 candidate, not kept)": "*_B0+F9_qb_expected_value-tune-final_*.csv.gz"}
    d = pg[["game_id", "season", "week", "margin", "mu_m"]].copy()
    for name, pat in files.items():
        f = _one(pat)
        assert f["season"].between(2009, 2015).all()
        d = d.merge(f[["game_id", "p"]].rename(columns={"p": name}), on="game_id", how="left", validate="1:1")
    tok = S.authorize(cfg, p2, p3, "tune", reason="descriptive before/after comparison of already-computed walk-forward forecasts (B0, Phase 2 candidates, "
                                                    "Phase 3 margin head) with the market and always-home on the tune window; no model fitted or selected")
    run_id = uuid.uuid4().hex[:12]
    mk = MK.market_forecasts(MK.load_market(cfg, tok))[["game_id", "p_home", "mu_m"]].rename(columns={"p_home": "p_mkt", "mu_m": "spread_mkt"})
    d = d.merge(mk, on="game_id", how="left", validate="1:1")
    d = d[d["margin"] != 0].reset_index(drop=True)
    assert len(d) == 1866 and d[list(files)].notna().all().all()
    sd = float(np.std(d["margin"] - d["mu_m"], ddof=1))
    head = "Phase 3 joint model, margin head (sign of mu_m; probability by normal approximation)"
    d[head] = normal_cdf(d["mu_m"].to_numpy(float) / sd)
    y = (d["margin"] > 0).to_numpy()
    groups = np.array([f"{a}-{b}" for a, b in zip(d["season"], d["week"])])
    base = SU.model_pick_credit(y, d[list(files)[0]].to_numpy(float))
    base_ll = logloss_per_game(y.astype(float), d[list(files)[0]].to_numpy(float))
    rows = {}
    for name in list(files) + [head]:
        p = d[name].to_numpy(float)
        r = SU.straight_up_summary(d["margin"], p, d["season"], d["week"], tier="development", market_p_home=d["p_mkt"], market_spread=d["spread_mkt"],
                                   n_boot=4000)
        cr = SU.model_pick_credit(y, p)
        acc_diff = mean_ci(cr - base, groups, n_boot=4000, level=0.95, seed=7)
        ll_diff = mean_ci(logloss_per_game(y.astype(float), p) - base_ll, groups, n_boot=4000, level=0.95, seed=8)
        rows[name] = {"n": r["n"], "accuracy": r["accuracy"], "exact_ci": [r["exact"]["ci_low"], r["exact"]["ci_high"]], "logloss": r["logloss"],
                      "brier": r["brier"], "ece": r["ece"], "by_season": {k: v["accuracy"] for k, v in r["by_season"].items()},
                      "minus_B0_accuracy": acc_diff, "minus_B0_logloss": ll_diff,
                      "minus_market_accuracy": {k: r["comparisons"]["market_favourite"][k] for k in ("model_minus_other", "ci_low", "ci_high")},
                      "mcnemar_vs_market": r["comparisons"]["market_favourite"]["mcnemar"],
                      "logloss_same_games_as_market_probability": r["market"]["model_logloss_same_games"]}
        if name == list(files)[0]:
            market = r["market"]
            always_home = r["comparisons"]["always_home"]["other_accuracy"]
    mc = SU.market_pick_credit(y, d["p_mkt"].to_numpy(float), d["spread_mkt"].to_numpy(float))
    market_by_season = {int(s): float(np.nanmean(mc[d["season"].to_numpy() == s])) for s in sorted(d["season"].unique())}
    out = {"run_id": run_id, "window": "tune 2009-2015, 1,866 non-tie games (development data; NOT out-of-sample, NOT evidence for the 65% target)",
           "models": rows, "v0_references_summary_only": V0_REFERENCES,
           "market": {**market, "by_season": market_by_season}, "always_home_accuracy": always_home, "margin_head_residual_sd": sd}
    (HERE / "model_comparison_tune.json").write_text(json.dumps(out, indent=1, default=float))
    S.record_completed(cfg, p3, window="tune", comparison=None, run_id=run_id)
    return out


if __name__ == "__main__":
    o = main()
    print("run", o["run_id"])
    for k, v in o["models"].items():
        a, l = v["minus_B0_accuracy"], v["minus_B0_logloss"]
        print(f"{k[:60]:60s} acc {v['accuracy']:.4f} ll {v['logloss']:.4f} | vs B0 acc {a['value']:+.4f} ({a['ci_low']:+.4f},{a['ci_high']:+.4f})"
              f" ll {l['value']:+.4f} ({l['ci_low']:+.4f},{l['ci_high']:+.4f}) | vs mkt {v['minus_market_accuracy']['model_minus_other']:+.4f} p={v['mcnemar_vs_market']['p_two_sided']:.3f}")
    m = o["market"]
    print("market acc", round(m["accuracy"], 4), "ll", round(m["logloss"], 4), "n_prob", m["n_with_probability"], "always_home", round(o["always_home_accuracy"], 4))
