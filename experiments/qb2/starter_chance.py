"""The registered check of the corrected starter chance (docs/research/PREREG_STARTER_CHANCE_2026-12-30.md). Names only: no game result is read.

    PYTHONPATH=. python experiments/qb2/starter_chance.py
"""
import json
from pathlib import Path

import numpy as np

from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.settings import load_data_cfg
from nflpred.features import pit
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from qb_chance import OUTCOMES, override_and_correct

cfg = load_config()
pg = PregameData(cfg, load_data_cfg(cfg))
ctx = pit.make_context(pg.table("dim_game"), "final", load_phase2_config(), cfg.asof, PHASE1_RULE, team_game=pg.table("team_game"), qb_game=pg.table("qb_game"), injuries=pg.injuries_asof("final"))
d = override_and_correct(ctx, pg.depth_asof("final")[1])
counts = {int(s): {o: int((g["outcome"] == o).sum()) for o in OUTCOMES} for s, g in d[d["outcome"].notna()].groupby("season")}
t = d[(d["season"] == 2026) & d["outcome"].notna()].reset_index(drop=True)
score = {k: np.log([r[f"{k}_{r['outcome']}"] for _, r in t.iterrows()]) for k in ("old", "new")}
diff = score["new"] - score["old"]
teams = t["team"].to_numpy()
groups = [diff[teams == x] for x in np.unique(teams)]
rng = np.random.default_rng(20261230)
boot = []
for _ in range(10_000):
    pick = [groups[i] for i in rng.integers(0, len(groups), len(groups))]
    boot.append(np.concatenate(pick).mean())
lo = float(np.quantile(boot, 0.05))
out = {"counts_by_season": counts, "tested_on": 2026, "team_games": len(t), "teams": len(groups),
       "chances_before": {o: round(float(t[f"old_{o}"].mean()), 4) for o in OUTCOMES}, "chances_after": {o: round(float(t[f"new_{o}"].mean()), 4) for o in OUTCOMES},
       "mean_log_score": {k: round(float(v.mean()), 4) for k, v in score.items()}, "improvement": round(float(diff.mean()), 4), "one_sided_95_lower_bound": round(lo, 4),
       "adopt": bool(diff.mean() > 0 and lo > 0)}
Path(__file__).with_name("starter_chance.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
