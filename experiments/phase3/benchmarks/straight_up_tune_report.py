"""The full straight-up report (nflpred/evaluation/straight_up.py) on the TUNE window 2009-2015, for both B0 readings, against always-home and the market
favourite. It is a dress rehearsal of the report a pre-declared evaluation would produce on unseen games. These are development numbers, not evidence for
the 65% target.

Inputs:
- B0 classifier: Phase 2's walk-forward probabilities (data/runs/phase2/*B0-tune-final*.csv.gz, run record experiments/phase2/runs/*B0-tune-final*.json).
- B0 margin head: the S5 margin means (experiments/phase3/s5/tune_per_game.csv.gz, run 08073b1cfb46), turned into a probability by the normal
  approximation with the S5 tune residual sd. The pick depends only on the sign of mu_m, so the probability matters only for log loss and calibration,
  which are labelled approximate.
- Market: favourite by spread sign, then de-vigged moneyline on a pick'em (design 2.3); read for the tune seasons through the authorised reader (logged first). Benchmark only.
- Playoffs: weeks above 17 (the 2009-2015 regular season is 17 weeks).

No model is fitted or selected and no variant is added.
Run: PYTHONPATH=. python experiments/phase3/benchmarks/straight_up_tune_report.py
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
from nflpred.evaluation.calibration import normal_cdf
from nflpred.features.config import load_phase2_config
from nflpred.phase3_config import load_phase3_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main() -> dict:
    cfg = load_config()
    p2, p3 = load_phase2_config(cfg.paths.root / "config" / "phase2.toml"), load_phase3_config()
    pg = pd.read_csv(ROOT / "experiments" / "phase3" / "s5" / "tune_per_game.csv.gz")
    clf_file = sorted(glob.glob(str(ROOT / "data" / "runs" / "phase2" / "*_B0-tune-final_*.csv.gz")))
    assert len(clf_file) == 1, clf_file
    clf = pd.read_csv(clf_file[0])
    assert pg["season"].between(2009, 2015).all() and clf["season"].between(2009, 2015).all()
    tok = S.authorize(cfg, p2, p3, "tune", reason="descriptive benchmark: full straight-up report (straight_up.py) for B0 on the tune window against always-home and the market favourite; no model fitted or selected")
    run_id = uuid.uuid4().hex[:12]
    mk = MK.market_forecasts(MK.load_market(cfg, tok))[["game_id", "p_home", "mu_m"]].rename(columns={"p_home": "p_mkt", "mu_m": "spread_mkt"})
    d = pg.merge(clf[["game_id", "p", "y"]], on="game_id", how="left", validate="1:1").merge(mk, on="game_id", how="left", validate="1:1")
    nt = d[d["margin"] != 0]
    assert nt["p"].notna().all() and ((nt["margin"] > 0).astype(int) == nt["y"]).all()        # the classifier file covers exactly the non-tie games, with the same outcomes
    sd = float(np.std(d["margin"] - d["mu_m"], ddof=1))
    d["p_margin_head"] = normal_cdf(d["mu_m"].to_numpy(float) / sd)
    d["p"] = d["p"].fillna(0.5)                                                                  # only ties lack a classifier probability, and ties are excluded
    out = {"run_id": run_id, "window": "tune 2009-2015 (development data, NOT evidence for the target)", "margin_head_residual_sd": sd}
    md = ["<!-- written by experiments/phase3/benchmarks/straight_up_tune_report.py; development data, not evidence for the 65% target -->\n"]
    for name, col in (("B0 classifier (Phase 2 walk-forward probabilities)", "p"), ("B0 margin head (sign of mu_m; probability by normal approximation, log loss approximate)", "p_margin_head")):
        r = SU.straight_up_summary(d["margin"], d[col], d["season"], d["week"], tier="development", is_playoff=d["week"] > 17, market_p_home=d["p_mkt"],
                                   market_spread=d["spread_mkt"], n_boot=4000, level=0.95)
        out[col] = r
        md.append(SU.render_markdown(f"Tune 2009-2015: {name}", r))
    (HERE / "straight_up_tune_report.json").write_text(json.dumps(out, indent=1, default=float))
    (HERE / "straight_up_tune_report.md").write_text("\n".join(md))
    S.record_completed(cfg, p3, window="tune", comparison=None, run_id=run_id)
    return out


if __name__ == "__main__":
    o = main()
    for k in ("p", "p_margin_head"):
        r = o[k]
        print(k, round(r["accuracy"], 4), r["n"], round(r["logloss"], 4), {c: round(v["model_minus_other"], 4) for c, v in r["comparisons"].items()})
