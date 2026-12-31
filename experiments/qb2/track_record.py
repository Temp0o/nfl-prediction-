"""Everything the performance page shows about past seasons, in one file, from the saved per-game predictions. Tunes nothing, opens nothing new.

2016-2021: the one registered test of the frozen model (experiments/phase3/confirm). 2009-2015: walk-forward, development window, also used to choose the model.
2024-2025: contaminated, descriptive (D6). 2022-2023: the final test of the frozen models, once (experiments/phase3/validation).

    PYTHONPATH=. python experiments/qb2/track_record.py                  # everything, from the saved per-game predictions
    PYTHONPATH=. python experiments/qb2/track_record.py --from-reports   # add or refresh what comes from the reports of the 2016-2021 and 2022-2023 tests
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nflpred.config import load_config
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation.calibration import calibration_slope_intercept
from nflpred.evaluation.metrics import brier_per_game, logloss_per_game
from nflpred.evaluation.straight_up import clopper_pearson
from nflpred.features.config import load_phase2_config
from nflpred.models import qb2
from nflpred.phase3_config import load_phase3_config

HERE = Path(__file__).resolve().parent
P3 = HERE.parent / "phase3"
BANDS = ((0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 0.8), (0.8, 1.01))


def count(y, p) -> dict:
    k, n = int(((p > 0.5) == (y == 1)).sum()), len(y)
    return {"games": n, "correct": k, "accuracy": k / n, "ci95": list(clopper_pearson(k, n, 0.025, 0.025))}


def full(d: pd.DataFrame, name: str) -> dict:
    y, p = d["y"].to_numpy(), d[name].to_numpy()
    c = np.maximum(p, 1 - p)
    return {**count(y, p), "logloss": float(logloss_per_game(y, p).mean()), "brier": float(brier_per_game(y, p).mean()), "calibration": calibration_slope_intercept(y, p),
            "by_season": {int(s): count(g["y"].to_numpy(), g[name].to_numpy()) for s, g in d.groupby("season")},
            "by_confidence": [{"from": lo, "to": min(hi, 1.0), **count(y[q], p[q]), "mean_confidence": float(c[q].mean())} for lo, hi in BANDS if (q := (c >= lo) & (c < hi)).any()]}


def margins() -> dict:
    """How far off the projected margin was on 2009-2015: the same walk-forward fits as the saved probabilities."""
    df = pd.read_pickle(HERE.parents[1] / "data" / "v1" / "round4_frame.pkl")
    tok = S.authorize(load_config(), load_phase2_config(), load_phase3_config(), "tune", reason="descriptive margin error of the frozen N1 on 2009-2015 for the performance page; tunes nothing")
    e, sd = [], []
    for s in tok.seasons:
        te = df[(df["season"] == s) & df["margin"].notna()]
        m = qb2.fit(df[df["season"] < s], s, offset=False)
        e.append(te["margin"].to_numpy() - m.margin(te).to_numpy())
        sd.append(np.full(len(te), m.margin_sd))
    e, sd = np.concatenate(e), np.concatenate(sd)
    return {"games": len(e), "mean_absolute_error": float(np.abs(e).mean()), "root_mean_square_error": float(np.sqrt((e ** 2).mean())), "median_absolute_error": float(np.median(np.abs(e))),
            "within_half_range": float((np.abs(e) <= 0.6745 * sd).mean())}


def confirm_window() -> dict:
    """2016-2021, copied from the registered test's own report; nothing is scored again."""
    r = json.loads((P3 / "confirm" / "n1_confirm.json").read_text())
    keep = ("games", "correct", "accuracy", "ci95", "logloss", "brier", "calibration", "by_season", "by_confidence")
    pick = lambda m: {k: m[k] for k in keep if k in m}  # noqa: E731
    fav, home = r["favorite"], r["always_home"]
    m = r["n1_margin"]
    return {"label": "One test on 2016-2021, declared before it was run and run once. Each season was predicted from earlier seasons only. This model had never been scored on these seasons, though two of its parts had been checked on some of them.",
            "model_version": "N1: the live model without the depth-chart starter (no usable charts existed) and without the recent-seasons home adjustment",
            "models": {"model": pick(r["models"]["N1"]), "baseline": pick(r["models"]["B0"]), "elo": pick(r["models"]["original_elo"]), "favourite": {**pick(r["models"]["market"]), **pick(fav), "probability_games": r["models"]["market"]["games"], "by_season": {k: {"accuracy": a} for k, a in fav["by_season"].items()}},
                       "home": {**home, "ci95": list(clopper_pearson(round(home["accuracy"] * home["games"]), home["games"], 0.025, 0.025))}},
            "model_minus_baseline": r["paired"]["N1 - B0"], "model_minus_favourite": r["paired"]["N1 - market"], "margin": m}


def final_window() -> dict:
    """2022-2023, copied from the final test's own report; nothing is scored again."""
    r = json.loads((P3 / "validation" / "final_2022_2023.json").read_text())
    keep = ("games", "correct", "accuracy", "ci95", "logloss", "brier", "calibration", "by_season", "by_confidence")
    pick = lambda m: {k: m[k] for k in keep if k in m}  # noqa: E731
    n = r["models"]["N1h"]["games"]
    return {"label": "The final test: the model was frozen, the rules were written down, and it was scored once on 2022 and 2023. An older model of this project had been scored on these seasons before, but nothing in this one was chosen from them. Each season was predicted from earlier seasons only.",
            "model_version": "N1h: the live model without the depth-chart starter (no usable charts existed)",
            "models": {"model": pick(r["models"]["N1h"]), "baseline": pick(r["models"]["B0"]), "elo": pick(r["models"]["original_elo"]), "favourite": {**pick(r["models"]["market"]), "probability_games": n},
                       "home": {"games": n, "accuracy": r["always_home"], "ci95": list(clopper_pearson(round(r["always_home"] * n), n, 0.025, 0.025))}},
            "model_minus_baseline": r["paired"]["N1h - B0"], "model_minus_favourite": r["paired"]["N1h - market"], "margin": {"mean_absolute_error": r["margin_error"]["N1h"]}}


def all_tests() -> dict:
    """The live model's recipe (N1h) on every season from 2009 to 2023, and how often its picks were right at each confidence on 2016-2023, the seasons not used to choose it."""
    a = pd.read_csv(P3 / "round6" / "round6_per_game.csv.gz")[["season", "y", "N1h"]]
    b = pd.read_csv(P3 / "validation" / "final_2022_2023_per_game.csv.gz")[["season", "y", "N1h"]]
    d = pd.concat([a, b], ignore_index=True)
    late = d[d["season"] >= 2016]
    return {"all_2009_2023": count(d["y"].to_numpy(), d["N1h"].to_numpy()), "bands_2016_2023": full(late, "N1h")["by_confidence"], "seasons_2016_2023": count(late["y"].to_numpy(), late["N1h"].to_numpy())}


def save(out: dict) -> None:
    out["windows"] |= {"2016-2021": confirm_window(), "2022-2023": final_window()}
    dev = pd.read_csv(P3 / "round4" / "round5_per_game.csv.gz").set_index("game_id")
    elo = pd.read_csv(HERE.parents[1] / "data" / "runs" / "20261209T182005Z_v0_elo_logreg-official_dev_064959c5.csv.gz").set_index("game_id")["p"]
    out["windows"]["2009-2015"]["models"]["elo"] = full(dev.assign(elo=elo.reindex(dev.index)), "elo")
    out["windows"] = {k: out["windows"][k] for k in ("2022-2023", "2016-2021", "2009-2015", "2024-2025")}
    out.pop("not_scored", None)
    out |= all_tests()
    (HERE / "track_record.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


def main() -> None:
    if "--from-reports" in sys.argv:
        return save(json.loads((HERE / "track_record.json").read_text()))
    dev = pd.read_csv(P3 / "round4" / "round5_per_game.csv.gz")
    rec = pd.read_csv(P3 / "recent" / "recent_report_per_game.csv.gz")
    r5, rr = json.loads((P3 / "round4" / "round5.json").read_text()), json.loads((P3 / "recent" / "recent_report.json").read_text())
    mk = json.loads((P3 / "benchmarks" / "straight_up_tune.json").read_text())
    cmp = json.loads((P3 / "benchmarks" / "model_comparison_tune.json").read_text())
    mrow = cmp["market"]
    fav, home = mk["market_favourite"], mk["always_home"]
    ci = lambda a, n: list(clopper_pearson(round(a * n), n, 0.025, 0.025))  # noqa: E731
    out = {"windows": {
        "2009-2015": {"label": "Test on 2009-2015, each season predicted from earlier seasons only. These seasons were also used to choose the model, so the figures lean slightly in its favor.",
                      "model_version": "N1: the model without the depth-chart starter (no such charts existed) and without the recent-seasons home adjustment",
                      "models": {"model": full(dev, "N1"), "baseline": full(dev, "B0"),
                                 "favourite": {"games": fav["n"], "accuracy": fav["accuracy"], "ci95": ci(fav["accuracy"], fav["n"]), "logloss": mrow["logloss"], "brier": mrow["brier"],
                                               "probability_games": mrow["n_with_probability"], "by_season": {s: {"accuracy": a} for s, a in fav["by_season"].items()}},
                                 "home": {"games": home["n"], "accuracy": home["accuracy"], "ci95": ci(home["accuracy"], home["n"])}},
                      "model_minus_baseline": {"logloss": {"value": -r5["models"]["B0"]["minus_C1"]["value"], "ci_low": -r5["models"]["B0"]["minus_C1"]["ci_high"], "ci_high": -r5["models"]["B0"]["minus_C1"]["ci_low"]},
                                               "accuracy": {"value": -r5["models"]["B0"]["accuracy_minus_C1"]["value"], "ci_low": -r5["models"]["B0"]["accuracy_minus_C1"]["ci_high"],
                                                            "ci_high": -r5["models"]["B0"]["accuracy_minus_C1"]["ci_low"]}},
                      "margin": margins()},
        "2024-2025": {"label": "One report on 2024-2025, made after the model was fixed. These seasons had been looked at before, so this is a description, not proof.",
                      "model_version": "QB2, the live version",
                      "models": {"model": full(rec, "QB2"), "baseline": full(rec, "B0"),
                                 "favourite": {**{k: rr["models"]["market"][k] for k in ("games", "correct", "accuracy", "ci95", "logloss", "brier", "calibration")},
                                               "by_season": rr["models"]["market"]["by_season"]},
                                 "home": {"games": rr["always_home"]["games"], "accuracy": rr["always_home"]["accuracy"], "ci95": ci(rr["always_home"]["accuracy"], rr["always_home"]["games"])}},
                      "model_minus_baseline": rr["paired"]["QB2 - B0"], "model_minus_favourite": rr["paired"]["QB2 - market"]}}}
    save(out)
    for w, d in out["windows"].items():
        for k, m in d["models"].items():
            print(w, k, m["games"], round(m["accuracy"], 4), [round(x, 3) for x in m["ci95"]], round(m.get("logloss", np.nan), 4), round(m.get("brier", np.nan), 4))
    print(out["windows"]["2009-2015"]["margin"], [(b["from"], b["games"], round(b["mean_confidence"], 3), round(b["accuracy"], 3)) for b in out["windows"]["2009-2015"]["models"]["model"]["by_confidence"]])
    print([(b["from"], b["games"], round(b["mean_confidence"], 3), round(b["accuracy"], 3)) for b in out["windows"]["2024-2025"]["models"]["model"]["by_confidence"]])


if __name__ == "__main__":
    main()
