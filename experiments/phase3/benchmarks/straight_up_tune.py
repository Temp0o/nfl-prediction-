"""Descriptive benchmark on the TUNE window only (2009-2015): straight-up winner accuracy of B0 and of the market favourite, on the same games.

Why: the owner's target is 65% straight-up on unseen games. Before any evaluation design, this measures how much headroom the market leaves above B0 on the
development seasons. It reads B0's saved walk-forward forecasts from the S5 run (experiments/phase3/s5/tune_per_game.csv.gz, run 08073b1cfb46). It reads
the market lines for the tune seasons through the authorised market reader: the tune window is logged first, and the log records completion afterwards.
No model is fitted or selected, and no variant is added. Market numbers are a benchmark only. They never feed a model.

Picks:
- B0 picks the home team when its margin mean mu_m > 0 and the away team when mu_m < 0. An exact 0 counts as a home pick; the count is reported.
- The market picks the favourite by spread_line (positive = home favoured). On a pick'em spread (0) it uses the de-vigged moneyline; if that is missing or
  exactly 0.5, the game counts as half right. The count is reported.
- Tied games are excluded.

Run: PYTHONPATH=. python experiments/phase3/benchmarks/straight_up_tune.py
"""
import json
import math
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from nflpred.config import load_config
from nflpred.evaluation import market as MK
from nflpred.evaluation import phase3_splits as S
from nflpred.features.config import load_phase2_config
from nflpred.phase3_config import load_phase3_config

HERE = Path(__file__).resolve().parent
S5 = HERE.parent / "s5"


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def season_t(acc_by_season: dict) -> tuple[float, float]:
    """95% Student-t interval of the mean of the per-season accuracies (seasons as the units)."""
    v = np.array(list(acc_by_season.values()), dtype=float)
    t975 = {6: 2.447, 7: 2.365}.get(len(v) - 1, 2.0)
    se = v.std(ddof=1) / math.sqrt(len(v))
    return float(v.mean() - t975 * se), float(v.mean() + t975 * se)


def main() -> dict:
    cfg = load_config()
    p2, p3 = load_phase2_config(cfg.paths.root / "config" / "phase2.toml"), load_phase3_config()
    pg = pd.read_csv(S5 / "tune_per_game.csv.gz")
    assert pg["season"].between(2009, 2015).all()
    tok = S.authorize(cfg, p2, p3, "tune", reason="descriptive benchmark: straight-up accuracy of B0 (saved S5 forecasts) and the market favourite on the tune window; no model fitted or selected")
    run_id = uuid.uuid4().hex[:12]
    lines = MK.market_forecasts(MK.load_market(cfg, tok))
    d = pg.merge(lines[["game_id", "mu_m", "p_home"]].rename(columns={"mu_m": "spread"}), on="game_id", how="left", validate="1:1")
    d = d[d["margin"] != 0].reset_index(drop=True)
    home_won = (d["margin"] > 0).to_numpy()
    b0_home = (d["mu_m"] >= 0).to_numpy()
    b0_right = (b0_home == home_won).astype(float)
    sp, ph = d["spread"].to_numpy(float), d["p_home"].to_numpy(float)
    has_line = np.isfinite(sp)
    mk_right = np.full(len(d), np.nan)
    fav_home = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, np.where(np.isfinite(ph) & (ph != 0.5), (ph > 0.5).astype(float), np.nan)))
    mk_right[has_line] = np.where(np.isnan(fav_home[has_line]), 0.5, (fav_home[has_line] == home_won[has_line]).astype(float))
    n_pickem = int(np.sum(has_line & (sp == 0)))
    n_pickem_half = int(np.sum(has_line & np.isnan(fav_home)))
    both = has_line
    out = {"window": "tune 2009-2015", "results_source": "experiments/phase3/s5/tune_per_game.csv.gz (run 08073b1cfb46)", "run_id": run_id,
           "n_non_tie": int(len(d)), "n_with_line": int(both.sum()), "n_b0_exact_zero_margin": int(np.sum(d["mu_m"].to_numpy() == 0)),
           "n_market_pickem_spread": n_pickem, "n_market_counted_half": n_pickem_half}
    for name, right, mask in (("always_home", home_won.astype(float), np.ones(len(d), bool)), ("B0", b0_right, np.ones(len(d), bool)),
                              ("B0_on_games_with_line", b0_right, both), ("market_favourite", mk_right, both)):
        r, s = right[mask], d["season"].to_numpy()[mask]
        by = {int(k): float(r[s == k].mean()) for k in sorted(set(s.tolist()))}
        lo, hi = wilson(r.sum(), len(r))
        out[name] = {"n": int(len(r)), "accuracy": float(r.mean()), "wilson95": [lo, hi], "by_season": by, "season_t95": list(season_t(by))}
    agree = (b0_home == (fav_home == 1.0)) & both & ~np.isnan(fav_home)
    dis = both & ~np.isnan(fav_home) & ~agree
    out["agreement"] = {"share_same_pick": float(agree.sum() / (both & ~np.isnan(fav_home)).sum()), "n_disagree": int(dis.sum()),
                        "B0_right_when_disagree": float(b0_right[dis].mean()) if dis.any() else None,
                        "market_right_when_disagree": float(mk_right[dis].mean()) if dis.any() else None}
    out["B0_by_pick_side"] = {"picked_home": {"n": int(b0_home.sum()), "accuracy": float(b0_right[b0_home].mean())},
                              "picked_away": {"n": int((~b0_home).sum()), "accuracy": float(b0_right[~b0_home].mean())}}
    (HERE / "straight_up_tune.json").write_text(json.dumps(out, indent=1))
    S.record_completed(cfg, p3, window="tune", comparison=None, run_id=run_id)
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
