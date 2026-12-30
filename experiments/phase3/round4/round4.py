"""Round 4 (pre-registered in docs/research/PREREG_ROUND4_2026-12-30.md before this ran). Tune window 2009-2015 only; frames stop at 2015.

    PYTHONPATH=. python experiments/phase3/round4/round4.py            # build frames (cached in data/, not in git) and run the family
"""
from __future__ import annotations

import glob
import json
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nflpred.config import load_config
from nflpred.evaluation import phase2_suite as P2S
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation import phase3_suite as P3S
from nflpred.evaluation import qb_study as QS
from nflpred.evaluation import rating_study as RS
from nflpred.evaluation.bootstrap import bootstrap_means, mean_ci
from nflpred.evaluation.calibration import calibration_slope_intercept
from nflpred.evaluation.metrics import brier_per_game, logloss_per_game
from nflpred.evaluation.multiplicity import analyze_family, season_improvement_share
from nflpred.features import labels, pit
from nflpred.features import round4 as R4
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.models import game_model as G
from nflpred.models import qb_plus
from nflpred.phase3_config import load_phase3_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LAST = 2015
SEED, N_BOOT = 20261230, 4000
SAVED = {"B0": "*_B0-tune-final_*.csv.gz", "B0+F1": "*_B0+F1_score_ridge-tune-final_*.csv.gz", "B0+F9": "*_B0+F9_qb_expected_value-tune-final_*.csv.gz"}
P2_GROUPS = ["elo", "context", "score_ridge", "qb_expected_value", "epa_ratings", "early_down", "explosive_rates", "sack_rates",
             "turnover_penalty_rates", "cpoe_air_yards", "context_additions"]
C1 = G.B0_FEATURES + G.GROUP_FEATURES["score_ridge"] + G.GROUP_FEATURES["qb_expected_value"]
ADD = {
    "form3": ("form3_resid", "form3_epa"), "form5": ("form5_resid", "form5_epa"), "form8": ("form8_resid", "form8_epa"), "form10": ("form10_resid", "form10_epa"),
    "venue_split": ("split_home", "split_away"), "vs_strength": ("vs_strong", "vs_weak"), "h2h": ("h2h_resid",),
    "coaching": ("coach_tenure_diff", "coach_debut_home", "coach_debut_away"),
    "travel": ("travel_away_kmi", "travel_home_kmi", "tz_shift_away", "early_body_clock_away", "away_second_straight_road"),
    "late_season": ("elo_x_late", "elo_x_playoff", "margin_x_late"), "late_down": ("late_down_edge",), "red_zone": ("red_zone_edge",),
    "pressure": ("pressure_edge",), "special_teams": ("special_edge",), "epa": G.GROUP_FEATURES["epa_ratings"],
    "qb_change": ("qb_change_diff",),
}
WIDE = C1 + tuple(c for g in ("form5", "venue_split", "vs_strength", "h2h", "coaching", "travel", "late_season", "late_down", "red_zone", "pressure",
                              "special_teams", "epa", "qb_change") for c in ADD[g]) \
    + tuple(c for g in ("early_down", "explosive_rates", "sack_rates", "turnover_penalty_rates", "cpoe_air_yards", "context_additions") for c in G.GROUP_FEATURES[g])
DIAGNOSTICS = {"noise": ("noise",), "observed_weather": ("wx_wind", "wx_cold")}


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def _expit(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


# ------------------------------------------------------------------ frame
def build(cfg, p2) -> pd.DataFrame:
    dg, tg = RS.load_inputs(cfg)
    qg, inj = QS.load_qb_inputs(cfg)
    dg = dg[dg["season"].astype("int64") <= LAST]
    keep = dg["game_id"]
    raw = ROOT / "data" / "v1" / "raw" / "pbp"
    with ProcessPoolExecutor(4) as ex:
        extra = pd.concat(ex.map(R4.extra_team_game, [raw / f"play_by_play_{s}.csv.gz" for s in range(1999, LAST + 1)]), ignore_index=True)
    st, rows = inj["final"]
    ctx = pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, team_game=tg[tg["game_id"].isin(keep)], qb_game=qg[qg["game_id"].isin(keep)],
                           injuries=(st[st["game_id"].isin(keep)], rows[rows["game_id"].isin(keep)]))
    base = pit.build_frame(ctx, P2_GROUPS).df
    parts = [R4.form(ctx, k) for k in R4.FORM_WINDOWS] + [f(ctx) for f in (R4.venue_split, R4.versus_strength, R4.head_to_head, R4.coaching, R4.travel, R4.kalman, R4.cleaned_margin, R4.luck_margin, R4.qb_change)]
    parts += [R4.rate_rating(ctx, extra, n) for n in R4.RATE_RECIPES] + [R4.special_teams(ctx, extra), R4.late_season(base)]
    f = pd.concat([base.set_index("game_id")] + parts, axis=1, verify_integrity=True).reset_index(names="game_id")
    assert len(f) == len(base)
    f["noise"] = np.random.default_rng(SEED).standard_normal(len(f))
    wx = dg.set_index("game_id")[["temp", "wind", "roof"]].reindex(f["game_id"])       # DIAGNOSTIC ONLY: observed at the game
    indoors = wx["roof"].isin(["dome", "closed"]).to_numpy()
    f["wx_wind"] = np.where(indoors, 0.0, wx["wind"].astype("float64").to_numpy())
    f["wx_cold"] = np.where(indoors, 0.0, (wx["temp"].astype("float64").to_numpy() < 32).astype(float))
    return labels.attach_labels(f, dg)


# ------------------------------------------------------------------ models: each is fit(train) -> predict(test)
def logit_model(features, C=0.05, seasons=None, half_life=None, offset=False):
    f = list(features)

    def run(train, test, target):
        if seasons:
            train = train[train["season"] >= target - seasons]
        if C == 0.05:
            m = G.logreg_factory()
        else:
            m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        kw = {}
        if half_life:
            w = qb_plus._season_weights(train["season"], target, half_life)
            kw["logisticregression__sample_weight"] = w * len(w) / w.sum()              # same total weight, so the penalty means the same
        m.fit(train[f], train["home_win"], **kw)
        b = qb_plus.recency_intercept(m.decision_function(train[f]), train["home_win"], train["season"], target) if offset else 0.0
        return _expit(m.decision_function(test[f]) + b)
    return run


def tree_model(features, kind):
    f = list(features)

    def run(train, test, target):
        if kind == "hgb":
            m = HistGradientBoostingClassifier(learning_rate=0.03, max_iter=150, max_leaf_nodes=4, min_samples_leaf=100, l2_regularization=10.0,
                                               early_stopping=False, random_state=SEED)
        else:
            m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              RandomForestClassifier(500, min_samples_leaf=40, max_features="sqrt", random_state=SEED, n_jobs=4))
        return m.fit(train[f], train["home_win"]).predict_proba(test[f])[:, 1]
    return run


def margin_model(features):
    f = list(features)

    def run(train, test, target):
        m = G.margin_factory().fit(train[f], train["margin"])
        return G.margin_to_win_prob(m.predict(test[f]), m.predict_sigma(test[f]))
    return run


def models() -> dict:
    swap = lambda new: tuple(new if c == "score_margin_edge" else c for c in C1)  # noqa: E731
    out = {"B0": logit_model(G.B0_FEATURES), "B0+F1": logit_model(G.B0_FEATURES + G.GROUP_FEATURES["score_ridge"]),
           "B0+F9": logit_model(G.B0_FEATURES + G.GROUP_FEATURES["qb_expected_value"]), "C1": logit_model(C1)}
    out |= {k: logit_model(C1 + v) for k, v in ADD.items()}
    out |= {"wide_logit": logit_model(WIDE, C=0.005), "kalman": logit_model(swap("kal_z")), "clean_margin": logit_model(swap("clean_margin_edge")), "luck_margin": logit_model(swap("luck_margin_edge")),
            "hgb_c1": tree_model(C1, "hgb"), "hgb_wide": tree_model(WIDE, "hgb"), "rf_c1": tree_model(C1, "rf"), "rf_wide": tree_model(WIDE, "rf"),
            "last5": logit_model(C1, seasons=5), "hl3": logit_model(C1, half_life=3.0), "hl6": logit_model(C1, half_life=6.0),
            "recency_intercept": logit_model(C1, offset=True), "margin_head": margin_model(C1)}
    out |= {f"DIAG {k}": logit_model(C1 + v) for k, v in DIAGNOSTICS.items()}
    return out


BLENDS = {"avg_ratings": ("B0", "B0+F1", "B0+F9"), "avg_learners": ("C1", "hgb_wide", "rf_wide"), "avg_heads": ("C1", "margin_head")}


def walk(df: pd.DataFrame, scored, runs: dict) -> pd.DataFrame:
    """Same rule as evaluation.walkforward (train on earlier seasons, no ties); refuses anything but an authorised window."""
    if list(scored.seasons) != list(range(2009, LAST + 1)) or int(df["season"].max()) > LAST:
        raise SystemExit("this runner scores the tune window only")
    d = df[df["tie"] == 0]
    parts = []
    for s in scored.seasons:
        train, test = d[d["season"] < s], d[d["season"] == s]
        parts.append(pd.DataFrame({"game_id": test["game_id"].to_numpy(), "season": s, "week": test["week"].to_numpy(), "y": test["home_win"].to_numpy(float),
                                   **{k: run(train, test, s) for k, run in runs.items()}}))
    return pd.concat(parts, ignore_index=True)


def summarise(P: pd.DataFrame, names: list[str]) -> dict:
    y, season = P["y"].to_numpy(), P["season"].to_numpy()
    groups = np.array([f"{a}-{b}" for a, b in zip(season, P["week"])])
    ll = {k: logloss_per_game(y, P[k]) for k in names}
    right = {k: ((P[k].to_numpy() > 0.5) == (y == 1)).astype(float) for k in names}
    out = {}
    for k in names:
        d1, d0 = ll[k] - ll["C1"], ll[k] - ll["B0"]
        per = {int(s): float(d1[season == s].mean()) for s in np.unique(season)}
        a, b = np.clip(P["C1"].to_numpy(), 1e-9, 1 - 1e-9), P[k].to_numpy()
        out[k] = {"accuracy": float(right[k].mean()), "logloss": float(ll[k].mean()), "brier": float(brier_per_game(y, P[k]).mean()),
                  "calibration": calibration_slope_intercept(y, P[k].to_numpy()), "minus_C1": mean_ci(d1, groups, n_boot=N_BOOT, level=0.95, seed=SEED),
                  "minus_B0": mean_ci(d0, groups, n_boot=N_BOOT, level=0.95, seed=SEED + 1),
                  "accuracy_minus_C1": mean_ci(right[k] - right["C1"], groups, n_boot=N_BOOT, level=0.95, seed=SEED + 2),
                  "accuracy_minus_B0": mean_ci(right[k] - right["B0"], groups, n_boot=N_BOOT, level=0.95, seed=SEED + 3),
                  "per_season_minus_C1": per, "seasons_better_than_C1": int(sum(v < 0 for v in per.values())),
                  "one_sided_p_vs_C1": float(np.mean(bootstrap_means(d1, groups, N_BOOT, SEED) >= 0)) if k != "C1" else None,
                  "distance_from_C1": float(np.sqrt(np.mean(a * (1 - a) * (_logit(b) - _logit(a)) ** 2))),
                  "accuracy_by_season": {int(s): float(right[k][season == s].mean()) for s in np.unique(season)}}
    return out


def season_forward(P: pd.DataFrame, pool: list[str]) -> dict:
    """Pick the variant with the lowest log loss on EARLIER tune seasons only, score it on the next one."""
    y, season = P["y"].to_numpy(), P["season"].to_numpy()
    ll = {k: logloss_per_game(y, P[k]) for k in pool}
    picks, dc, db, acc, n = {}, [], [], [], 0
    lb = logloss_per_game(y, P["B0"])
    for s in range(2011, LAST + 1):
        prev, now = season < s, season == s
        best = min(pool, key=lambda k: ll[k][prev].mean())
        picks[s] = best
        dc.append(ll[best][now] - ll["C1"][now])
        db.append(ll[best][now] - lb[now])
        acc.append(((P[best].to_numpy()[now] > 0.5) == (y[now] == 1)).astype(float) - ((P["C1"].to_numpy()[now] > 0.5) == (y[now] == 1)).astype(float))
    m = season >= 2011
    groups = np.array([f"{a}-{b}" for a, b in zip(season[m], P["week"][m])])
    return {"picks": picks, "n_games": int(m.sum()), "logloss_minus_C1": mean_ci(np.concatenate(dc), groups, n_boot=N_BOOT, level=0.95, seed=SEED),
            "logloss_minus_B0": mean_ci(np.concatenate(db), groups, n_boot=N_BOOT, level=0.95, seed=SEED),
            "accuracy_minus_C1": mean_ci(np.concatenate(acc), groups, n_boot=N_BOOT, level=0.95, seed=SEED),
            "beats_C1": bool(np.concatenate(dc).mean() < 0)}


def main() -> None:
    cfg, p3 = load_config(), load_phase3_config()
    p2 = load_phase2_config()
    tok = S.authorize(cfg, p2, p3, "tune", reason="Round 4 (pre-registered 2026-12-30, owner's mission of the same day): K = 32 fixed variants against C1; tune 2009-2015 "
                                                  "only, reused window, development evidence only")
    df = build(cfg, p2)
    P = walk(df, tok, models())
    for k, parts in BLENDS.items():
        P[k] = _expit(np.mean([_logit(P[c]) for c in parts], axis=0))
    P = P.sort_values("game_id").reset_index(drop=True)
    repro = {}
    for k, pat in SAVED.items():
        f = sorted(glob.glob(str(ROOT / "data" / "runs" / "phase2" / pat)))
        assert len(f) == 1, (k, f)
        old = pd.read_csv(f[0]).sort_values("game_id").reset_index(drop=True)
        assert (old["game_id"] == P["game_id"]).all()
        repro[k] = float(np.abs(old["p"] - P[k]).max())
    if max(repro.values()) > 1e-9:
        raise SystemExit(f"VOID: the reference models do not reproduce the saved files: {repro}")
    names = [c for c in P.columns if c not in ("game_id", "season", "week", "y")]
    family = [k for k in names if k not in ("B0", "B0+F1", "B0+F9", "C1") and not k.startswith("DIAG")]
    assert len(family) == 32, len(family)
    res = summarise(P, names)
    y, season = P["y"].to_numpy(), P["season"].to_numpy()
    groups = np.array([f"{a}-{b}" for a, b in zip(season, P["week"])])
    diffs = {k: logloss_per_game(y, P[k]) - logloss_per_game(y, P["C1"]) for k in family}
    fam = analyze_family(diffs, groups, level=0.95, n_boot=N_BOOT, seed=SEED)
    upper = dict(zip(fam.names, fam.ci_simultaneous[:, 1]))
    p_family = dict(zip(fam.names, fam.p_maxt))
    for k in family:
        m = res[k]
        m["simultaneous_upper"], m["family_adjusted_p"] = float(upper[k]), float(p_family[k])
        m["survivor"] = bool(m["minus_C1"]["value"] < 0 and m["seasons_better_than_C1"] >= 5 and m["one_sided_p_vs_C1"] < 0.10)
        m["demonstrated"] = bool(m["simultaneous_upper"] < 0)
    run_id = uuid.uuid4().hex[:12]
    out = {"run_id": run_id, "label": "development, reused window 2009-2015", "n_games": len(P), "K": len(family), "reproduction_max_abs_diff": repro,
           "survivors": [k for k in family if res[k]["survivor"]], "demonstrated": [k for k in family if res[k]["demonstrated"]],
           "season_forward": season_forward(P, family + ["C1"]), "models": res}
    before = P3S.total_variants(cfg)
    P3S.log_variants(cfg, {"kind": "round4", "stage": "round4", "n_variants": len(family), "cumulative_before": before, "windows": ["tune"],
                           "note": "Round 4 pre-registered family against C1; B0, B0+F1, B0+F9, C1 re-walked to check reproduction (0 new); 2 diagnostics", "run_id": run_id})
    out["variants_cumulative_after"] = before + len(family)
    (HERE / "round4.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    P.to_csv(HERE / "round4_per_game.csv.gz", index=False, float_format="%.8f")
    df.to_pickle(ROOT / "data" / "v1" / "round4_frame.pkl")
    S.record_completed(cfg, p3, window="tune", comparison=None, run_id=run_id)
    show(out)


def show(out: dict) -> None:
    print("repro", out["reproduction_max_abs_diff"], "| survivors", out["survivors"], "| demonstrated", out["demonstrated"])
    for k, m in sorted(out["models"].items(), key=lambda kv: kv[1]["logloss"]):
        c = m["minus_C1"]
        print(f"{k:24s} acc {100 * m['accuracy']:.2f} ll {m['logloss']:.4f} brier {m['brier']:.4f} slope {m['calibration']['slope']:.2f} | vs C1 {c['value']:+.4f} "
              f"({c['ci_low']:+.4f},{c['ci_high']:+.4f}) seasons {m['seasons_better_than_C1']} p {m['one_sided_p_vs_C1']} simU {m.get('simultaneous_upper')} dist {m['distance_from_C1']:.3f}")
    print("season-forward", json.dumps(out["season_forward"], default=float))


if __name__ == "__main__":
    main()
