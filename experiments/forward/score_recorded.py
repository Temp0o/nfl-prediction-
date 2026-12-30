"""Score the B0 predictions recorded in the primary ledger on 2026-12-10 against final results. INFORMATIONAL: a small sample, provisional
entries, most of them made one or two weeks early. Not evidence for any accuracy claim and never used to select or tune a model.

    PYTHONPATH=. python experiments/forward/score_recorded.py --weeks 14 15 16 --data <data/v1 dir> --out <json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta


def exact_ci(k: int, n: int) -> list[float]:
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def summary(d: pd.DataFrame) -> dict:
    y, p = d["home_win"].to_numpy(float), d["p"].to_numpy(float)
    k = int(((p > 0.5) == (y == 1)).sum())
    fav = d[d["spread_line"].notna() & (d["spread_line"] != 0)]
    kf = int(((fav["spread_line"] > 0) == (fav["home_win"] == 1)).sum())
    return {"games": len(d), "correct": k, "accuracy": round(k / len(d), 4), "accuracy_ci95": exact_ci(k, len(d)),
            "log_loss": round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 4), "brier": round(float(np.mean((p - y) ** 2)), 4),
            "mean_confidence": round(float(np.mean(np.maximum(p, 1 - p))), 4), "home_team_won": int(y.sum()),
            "favourite_correct": kf, "favourite_games": len(fav)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, nargs="+", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ledger", type=Path, default=Path("experiments/ledger/primary.jsonl"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = [json.loads(x) for x in a.ledger.read_text().splitlines()]
    pred = pd.DataFrame([{**r["prediction"]} for r in rows if r["kind"] == "prediction"])
    pred["week"] = pred["game_id"].str.split("_").str[1].astype(int)
    pred = pred[pred["week"].isin(a.weeks)]
    dg = pd.read_csv(a.data / "processed/core/dim_game.csv.gz", low_memory=False).set_index("game_id")
    lines = pd.read_csv(a.data / "raw/games/games.csv", low_memory=False).set_index("game_id")
    d = pred.set_index("game_id").join(dg[["home_score", "away_score", "is_played"]]).join(lines[["spread_line"]])
    late = pd.to_datetime(d["issued_at"], utc=True) >= pd.to_datetime(d["kickoff_utc"], utc=True)
    if late.any():
        raise SystemExit(f"recorded after kickoff, refusing: {list(d.index[late])}")
    played = d["is_played"].fillna(False).astype(bool)
    ties = d[played & (d["home_score"] == d["away_score"])]
    s = d[played & (d["home_score"] != d["away_score"])].copy()
    s["home_win"] = (s["home_score"] > s["away_score"]).astype(int)
    s["p"] = s["p_home_win"].astype(float)
    fresh = (s["games_ahead_home"] == 0) & (s["games_ahead_away"] == 0)
    out = {"label": "INFORMATIONAL: provisional entries, small sample, no claim", "model": "B0", "weeks": a.weeks,
           "recorded": len(d), "not_yet_played": int((~played).sum()), "ties": len(ties), "all": summary(s)}
    if fresh.any():
        out["up_to_date_when_recorded (games_ahead 0)"] = summary(s[fresh])
    if (~fresh).any():
        out["recorded one or more games early"] = summary(s[~fresh])
    out["by_week"] = {int(w): summary(g) for w, g in s.groupby("week")}
    s["margin"] = s["home_score"] - s["away_score"]
    s["surprise"] = (s["margin"] - s["margin_mean"]).abs()
    wrong = s[(s["p"] > 0.5) != (s["home_win"] == 1)].copy()
    wrong["confidence"] = np.maximum(wrong["p"], 1 - wrong["p"])
    out["misses"] = [{"game_id": g, "confidence": round(float(r.confidence), 3), "margin_home": int(r.margin), "expected_margin_home": round(float(r.margin_mean), 1),
                      "market_also_wrong": bool((r.spread_line > 0) != (r.margin > 0))} for g, r in wrong.sort_values("confidence", ascending=False).iterrows()]
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(a.out.read_text())


if __name__ == "__main__":
    main()
