"""Save every model's probabilities for upcoming games BEFORE kickoff, as an informational forward record.

This is not the ledger: nothing here is official, nothing is written to experiments/ledger, and no result of a listed game is read.
A file is never overwritten. The commit that adds it, and the push time on GitHub, are the evidence that it existed before kickoff.
Market lines go to a separate file: they are a benchmark, never a model input.

    PYTHONPATH=. python experiments/forward/capture.py --week 17 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.settings import load_data_cfg
from nflpred.features import labels, pit
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.features.qb_chart import apply_override
from nflpred.models import game_model as G
from nflpred.models import qb2, qb_plus
from nflpred.provenance import sha256_file
from nflpred.ui import model_store

TARGET = 2026


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    now = datetime.now(timezone.utc)
    cfg, p2 = load_config(), load_phase2_config()
    dcfg = load_data_cfg(cfg)
    pg = PregameData(cfg, dcfg)
    dg, tg, qg = pg.table("dim_game"), pg.table("team_game"), pg.table("qb_game")
    injuries, depth = pg.injuries_asof("final"), pg.depth_asof("final")[1]
    kick = pd.to_datetime(dg["kickoff_utc"], utc=True)
    want = dg[(dg["season"] == TARGET) & (dg["week"] == a.week) & (kick > now) & ~dg["is_played"].fillna(False).astype(bool)]
    if want.empty:
        raise SystemExit("no upcoming game in that week: a finished game is never captured")
    ids = sorted(want["game_id"])

    def context():
        return pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, team_game=tg, qb_game=qg, injuries=injuries)

    c1 = qb_plus.build_frame(context(), None).df
    ctx = context()
    apply_override(ctx, depth)
    plus = qb_plus.build_frame(ctx, None).df

    def predict(frame: pd.DataFrame, spec: G.LadderSpec, offset: bool) -> pd.Series:
        train = labels.attach_labels(frame[frame["season"] < TARGET], dg[dg["season"] < TARGET])
        train = train[train["margin"].notna() & (train["tie"] == 0)]
        f = list(spec.features)
        model = spec.classifier().build().fit(train[f], train["home_win"])
        b = qb_plus.recency_intercept(model.decision_function(train[f]), train["home_win"], train["season"], TARGET) if offset else 0.0
        new = frame[frame["game_id"].isin(ids)].set_index("game_id").loc[ids]
        return pd.Series(1.0 / (1.0 + np.exp(-(model.decision_function(new[f]) + b))), index=ids)

    p = {"B0": predict(c1, G.b0(), False), "F1": predict(c1, G.with_groups("score_ridge"), False),
         "C1": predict(c1, qb_plus.spec(), False), "QBplus": predict(plus, qb_plus.spec(), True)}
    model, model_id = model_store.load(cfg, TARGET)                      # QB2 comes from its saved numbers, never refitted here
    live, _ = model_store.build_frame(cfg, pg)
    new = live.set_index("game_id", drop=False).loc[ids]
    p["QB2"], margin = model.predict(new), model.margin(new)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    head = {"captured_at_utc": now.isoformat(), "season": TARGET, "week": a.week, "qb2_model_id": model_id, "status": "informational, not official, not in the ledger",
            "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
            "data_sha256": {n: sha256_file(dcfg.core_dir / f"{n}.csv.gz") for n in ("dim_game", "team_game", "qb_game", "depth_chart", "injury_report")}}
    sched = want.set_index("game_id")
    games = [{"game_id": g, "kickoff_utc": pd.Timestamp(sched.loc[g, "kickoff_utc"]).strftime("%Y-%m-%dT%H:%M:%SZ"), "home": sched.loc[g, "home_team"], "away": sched.loc[g, "away_team"],
              "p_home_win": {m: round(float(s[g]), 6) for m, s in p.items()},
              "qb2_margin_home": round(float(margin[g]), 3)} for g in ids]
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{TARGET}_w{a.week:02d}_{stamp}.json"
    body = json.dumps({**head, "games": games}, indent=1) + "\n"
    lines = pd.read_csv(dcfg.raw_dir / "games" / "games.csv", low_memory=False).set_index("game_id")
    cols = [c for c in ("spread_line", "home_moneyline", "away_moneyline", "total_line") if c in lines]
    mk = [{"game_id": g, **{c: (None if pd.isna(lines.loc[g, c]) else float(lines.loc[g, c])) for c in cols}} for g in ids]
    market = json.dumps({"captured_at_utc": now.isoformat(), "note": "benchmark only; never a model input; lines as listed at capture time",
                         "games": mk}, indent=1) + "\n"
    for target, text in ((path, body), (a.out / f"{path.stem}_market_benchmark.json", market)):
        with open(target, "x") as fh:
            fh.write(text)
    print(path)


if __name__ == "__main__":
    main()
