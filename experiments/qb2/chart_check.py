"""Who really started when the depth chart and the last game's starter disagreed (2025 and 2026)? Names only: no game result is read, nothing is tuned.

    PYTHONPATH=. python experiments/qb2/chart_check.py
"""
import json
from pathlib import Path

import pandas as pd
from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.settings import load_data_cfg
from nflpred.features import pit, qb
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.features.qb_chart import chart_quarterbacks, apply_override
cfg=load_config(); pg=PregameData(cfg,load_data_cfg(cfg))
dg=pg.table("dim_game"); qg=pg.table("qb_game")
def ctx(): return pit.make_context(dg,"final",load_phase2_config(),cfg.asof,PHASE1_RULE,team_game=pg.table("team_game"),qb_game=qg,injuries=pg.injuries_asof("final"))
a=qb.starter_state(ctx())[["game_id","side","team","season","opener","c1","category"]].rename(columns={"c1":"last"})
c=ctx(); apply_override(c,pg.depth_asof("final")[1]); b=qb.starter_state(c)[["game_id","side","c1","category"]].rename(columns={"c1":"live","category":"live_cat"})
ch=chart_quarterbacks(pg.depth_asof("final")[1]); act=qg[qg.started.fillna(False).astype(bool)][["game_id","team","qb_id"]]
d=a.merge(b,on=["game_id","side"]).merge(ch,on=["game_id","team"]).merge(act,on=["game_id","team"])
d = d[d.season >= 2025]
out = {"question": "expected starter named before kickoff against the quarterback who started; no result read"}
for s, g in d.groupby("season"):
    x = g[g.live != g["last"]]
    out[int(s)] = {"team_games": len(g), "last_starter_right": round(float((g["last"] == g.qb_id).mean()), 4), "depth_chart_rule_right": round(float((g.live == g.qb_id).mean()), 4),
                   "disagreements": {"n": len(x), "chart_right": int((x.live == x.qb_id).sum()), "last_starter_right": int((x["last"] == x.qb_id).sum()), "neither": int(((x.live != x.qb_id) & (x["last"] != x.qb_id)).sum())},
                   "injury_status_known": int((g.live_cat != "unknown").sum())}
t = [out[k]["disagreements"] for k in out if k != "question"]
out["all_disagreements"] = {k: sum(z[k] for z in t) for k in t[0]}
Path(__file__).with_name("chart_check.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
