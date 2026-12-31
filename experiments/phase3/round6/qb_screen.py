"""Choose the constants of the second quarterback value on 1999-2008 only (training seasons, never scored). Reads no game result: the target is how efficient the offence was.

For every start of 2001-2008: does the value of that quarterback, known before the game, predict his offence's efficiency (EPA per play) in the game?
The actual starter is used here because the question is about the VALUE of a known player; forecasts never use him.

    PYTHONPATH=. python experiments/phase3/round6/qb_screen.py
"""
from __future__ import annotations

import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.data.settings import load_data_cfg
from nflpred.features import pit, qb
from nflpred.features import round6 as R6
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2] / "data" / "v1" / "raw" / "pbp"
LAST = 2008
G: dict = {}


def error(y, x, w) -> float:
    """Weighted mean squared error left by a straight line through (x, y)."""
    x1 = np.column_stack([np.ones(len(x)), x]) * np.sqrt(w)[:, None]
    r = y * np.sqrt(w) - x1 @ np.linalg.lstsq(x1, y * np.sqrt(w), rcond=None)[0]
    return float((r ** 2).sum() / w.sum())


def one(key) -> list[dict]:
    runs, opponent, hl = key
    ctx, starts, qr, draft = G["ctx"], G["starts"], G["runs"], G["draft"]
    base = R6.QBSpec(runs, opponent, hl)
    ev = R6.events(ctx, qr, base)
    early = ev.assign(before=ev.groupby("qb_id")["den"].cumsum() - ev["den"])
    early = early[early["before"] < qb.NOVICE_CAREER_N]
    x, yy, w = early["qb_id"].map(draft).fillna(np.log(R6.UNDRAFTED)).to_numpy(float), (early["num"] / early["den"]).to_numpy(), early["den"].to_numpy()
    centre = float(np.average(x, weights=w))
    slope = float(np.average((x - centre) * yy, weights=w) / np.average((x - centre) ** 2, weights=w))
    s = R6.sums(ev, base, starts["qb_id"], starts["cutoff_utc"])
    out = []
    for prior, dr in itertools.product((75.0, 150.0, 300.0, 600.0), (False, True)):
        sp = R6.QBSpec(runs, opponent, hl, prior, dr)
        v = R6.value(s, sp, starts["qb_id"], draft, slope, centre)
        ok = np.isfinite(v) & (starts["season"].to_numpy() >= 2001)
        y, n = starts["epa"].to_numpy()[ok], starts["plays"].to_numpy()[ok]
        e0 = error(y, np.zeros(ok.sum()), n)
        by = {int(a): 1 - error(y[m], v[ok][m], n[m]) / error(y[m], np.zeros(m.sum()), n[m]) for a in range(2001, LAST + 1) for m in [starts["season"].to_numpy()[ok] == a]}
        out.append({"runs": runs, "opponent": opponent, "half_life": hl, "prior": prior, "draft": dr, "r2": 1 - error(y, v[ok], n) / e0, "starts": int(ok.sum()), "draft_slope": slope, "draft_centre": centre, "r2_by_season": by})
    return out


def main() -> None:
    cfg, p2 = load_config(), load_phase2_config()
    pg = PregameData(cfg, load_data_cfg(cfg))
    dg = pg.table("dim_game")
    dg = dg[dg["season"].astype(int) <= LAST]
    keep = lambda t: t[t["game_id"].isin(dg["game_id"])]  # noqa: E731
    qg, tg = keep(pg.table("qb_game")), keep(pg.table("team_game"))
    ctx = pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, team_game=tg, qb_game=qg)
    with ProcessPoolExecutor(4) as ex:
        runs = pd.concat(ex.map(R6.quarterback_runs, [RAW / f"play_by_play_{s}.csv.gz" for s in range(1999, LAST + 1)]), ignore_index=True)
    eff = tg[["game_id", "team"]].assign(plays=(tg["off_dropback_n"] + tg["off_rush_n"]).astype(float), epa=((tg["off_dropback_epa_sum"] + tg["off_rush_epa_sum"]) / (tg["off_dropback_n"] + tg["off_rush_n"])).astype(float))
    starts = qg[qg["started"].fillna(False).astype(bool)][["game_id", "team", "qb_id"]].merge(ctx.targets[["game_id", "season", "cutoff_utc"]], on="game_id").merge(eff, on=["game_id", "team"]).dropna(subset=["epa"]).reset_index(drop=True)
    starts["season"] = starts["season"].astype(int)
    G.update(ctx=ctx, starts=starts, runs=runs, draft=R6.draft_x(pg.table("dim_player")))
    keys = list(itertools.product(("none", "scrambles", "all"), (False, True), (180.0, 365.0, 730.0, 1460.0)))
    with ProcessPoolExecutor(4) as ex:
        rows = [r for part in ex.map(one, keys) for r in part]
    rows.sort(key=lambda r: -r["r2"])
    now = next(r for r in rows if (r["runs"], r["opponent"], r["half_life"], r["prior"], r["draft"]) == ("none", False, 730.0, 300.0, False))
    qbs = qg[qg["started"].fillna(False).astype(bool)]["qb_id"].unique()
    json.dump({"seasons": "2001-2008 starts, history from 1999", "tried": len(rows), "chosen": rows[0], "first_version": now, "starters_with_a_known_draft_pick": float(np.mean([G["draft"].get(q, 0) < np.log(R6.UNDRAFTED) for q in qbs])), "all": rows},
              open(HERE / "qb_screen.json", "w"), indent=1)
    show = lambda r: {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k != "r2_by_season"}  # noqa: E731
    print("first version", show(now), {k: round(v, 3) for k, v in now["r2_by_season"].items()})
    for r in rows[:8] + rows[-2:]:
        print(show(r))
    print("chosen by season", {k: round(v, 3) for k, v in rows[0]["r2_by_season"].items()})
    for k in ("runs", "opponent", "half_life", "prior", "draft"):
        print(k, {str(v): round(float(np.mean([r["r2"] for r in rows if r[k] == v])), 5) for v in dict.fromkeys(r[k] for r in rows)})


if __name__ == "__main__":
    main()
