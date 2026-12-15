"""R2 (pre-registered in docs/research/PREREG_R2_INJURY_BURDEN_2026-12-15.md before any feature code or this script existed): does the
non-quarterback injury burden at the final cutoff add to the frozen shadow B0+F1? Family K = 1: candidate C = B0+F1+injury_burden.
Comparator: B0+F1. Tune 2009-2015 only; frames are built through 2015, so no later season is loaded.

Amendment A1 of the pre-registration (committed before authorisation, no outcome seen) adds: a tie tolerance (|season mean| < 1e-9 is a tie,
never a win), rule (b) over 2011-2015 (C better in >= 4 of 5), a coverage guard checked before authorisation and on the walked frame, and an
era diagnostic (per-fold coefficients of the value and missing-indicator columns; reported only, cannot change the decision).

Validity checks, run BEFORE the tune window is authorised (a failure uses no window):
  0. coverage guard on the feature (A1.3).
  1. per-game replay on the real reports: every report row of a 2009-2015 game that is known at or after that game's cutoff, or has no
     verifiable time, is added back with its content scrambled to the heaviest weight (Out, offensive line), together with a later
     at-cutoff copy of every usable row; the feature must not move. Negative control: the same scramble on rows known before the cutoff
     must move it.
  2. the Phase 2 harness (pit_check) on the real reports at three Saturdays T: invariance, replay (games after T deleted) and sensitivity.
  3. every cutoff moved 54 hours earlier: the real rows known between the moved and the real cutoff, scrambled or deleted, must not move the
     feature; the same scramble on rows known before the moved cutoff must.
Then, after authorisation: B0 and B0+F1 walked from the same frames must reproduce the saved Phase 2 run files to 1e-9, else the run is void.
Run: PYTHONPATH=. python experiments/phase3/r2/injury_burden.py
"""
import glob
import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from nflpred.config import load_config
from nflpred.data.settings import load_data_cfg
from nflpred.data.pregame import PregameData
from nflpred.evaluation import phase2_suite as P2S
from nflpred.evaluation import phase3_splits as S
from nflpred.evaluation import phase3_suite as P3S
from nflpred.evaluation import qb_study as QS
from nflpred.evaluation import rating_study as RS
from nflpred.evaluation import straight_up as SU
from nflpred.evaluation.bootstrap import bootstrap_means, mean_ci
from nflpred.evaluation.calibration import calibration_slope_intercept
from nflpred.evaluation.metrics import brier_per_game, logloss_per_game
from nflpred.evaluation.multiplicity import season_improvement_share
from nflpred.features import pit, pit_check
from nflpred.features.availability import PHASE1_RULE
from nflpred.features.config import load_phase2_config
from nflpred.features.injury_burden import COLUMNS, injury_burden
from nflpred.models import game_model as G
from nflpred.phase3_config import load_phase3_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SAVED = {"B0": "*_B0-tune-final_*.csv.gz", "B0+F1": "*_B0+F1_score_ridge-tune-final_*.csv.gz"}
CAND = "C B0+F1+injury_burden"
N_BOOT, SEED = 4000, 20261215
LAST = 2015
# Saturdays at noon UTC: that week's Wednesday-Friday reports are known before T and its Sunday games kick off after T, so the sensitivity
# control has rows to scramble (on a Tuesday no report of an upcoming game exists yet and the control would be vacuous).
REPLAY_T = ("2011-11-05 12:00", "2013-10-19 12:00", "2015-12-05 12:00")
TIE_TOL = 1e-9
RULE_B_SEASONS, RULE_B_MIN_WINS = (2011, 2012, 2013, 2014, 2015), 4
COVERAGE_MIN = {2009: (0.0, 0.0), 2010: (0.95, 1.0)} | {s: (0.99, 1.0) for s in range(2011, 2016)}    # season -> (min, max) non-missing share


def coverage(values: pd.DataFrame, season: pd.Series) -> dict:
    """Non-missing share of each injury column per tune season. `values` and `season` share an index."""
    return {int(s): {c: float(values.loc[season == s, c].notna().mean()) for c in COLUMNS} for s in sorted(COVERAGE_MIN)}


def check_coverage(cov: dict, where: str) -> None:
    bad = {s: v for s, v in cov.items() if not all(COVERAGE_MIN[s][0] <= x <= COVERAGE_MIN[s][1] for x in v.values())}
    if bad:
        raise SystemExit(f"VOID: injury coverage outside the pre-registered bounds ({where}): {bad}")


def _ctx(dg, p2, cfg, injuries):
    return pit.make_context(dg, "final", p2, cfg.asof, PHASE1_RULE, injuries=injuries)


def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return bool(np.array_equal(a[list(COLUMNS)].to_numpy(float), b[list(COLUMNS)].to_numpy(float), equal_nan=True))


def replay_checks(cfg, p2, dg_all: pd.DataFrame, injuries: dict) -> dict:
    """The pre-registered point-in-time checks on the real reports. Raises SystemExit('VOID ...') on any failure."""
    dg = dg_all[dg_all["season"].astype("int64") <= LAST]
    keep = dg["game_id"]
    st, rows = injuries["final"]
    st, rows = st[st["game_id"].isin(keep)], rows[rows["game_id"].isin(keep)]
    base = injury_burden(_ctx(dg, p2, cfg, (st, rows)))
    out = {"n_games": int(len(base)), "n_sides_with_value": int(base.notna().sum().sum())}
    season = dg.set_index("game_id")["season"].astype("int64").reindex(base.index)
    out["coverage_all_games"] = coverage(base, season)
    check_coverage(out["coverage_all_games"], "feature, all games, before authorisation")

    # 1. per-game: rows known at/after the game's own cutoff, or untimed, scrambled to the heaviest weight and added back
    raw = PregameData(cfg, load_data_cfg(cfg)).research_table("injury_report")
    cut = dg[["game_id", "cutoff_final_utc"]].rename(columns={"cutoff_final_utc": "cut"})
    raw = raw[raw["game_id"].isin(keep)].merge(cut, on="game_id", validate="m:1")
    late = raw[raw["known_at"].isna() | (raw["known_at"] >= raw["cut"])].copy()
    late["known_at"] = late["known_at"].where(late["known_at"].notna(), late["cut"])
    shadow = rows.merge(cut, on="game_id", validate="m:1")
    shadow["known_at"] = shadow["cut"]                                     # a later copy of every usable row, exactly at the cutoff
    add = pd.concat([late, shadow], ignore_index=True)
    add["report_status"], add["position_group"], add["known_at_basis"] = "OUT", "OL", "source_timestamp"
    add = add.drop(columns=["cut"])
    aug = pd.concat([rows, add[rows.columns.intersection(add.columns)]], ignore_index=True)
    moved_late = not _same(injury_burden(_ctx(dg, p2, cfg, (st, aug))), base)
    out["per_game_rows_added"] = {"late_or_untimed": int(len(late)), "at_cutoff_copies": int(len(shadow))}
    # negative control: the same scramble on rows known BEFORE the cutoff must move the feature
    neg = rows.copy()
    neg["report_status"], neg["position_group"] = "OUT", "OL"
    moved_neg = not _same(injury_burden(_ctx(dg, p2, cfg, (st, neg))), base)
    out["per_game_replay_unchanged"], out["per_game_negative_control_moved"] = (not moved_late), moved_neg
    if moved_late or not moved_neg:
        raise SystemExit(f"VOID: per-game replay check failed: {out}")

    # 2. the Phase 2 harness at fixed times T
    harness = {}
    for i, T in enumerate(REPLAY_T):
        T = pd.Timestamp(T, tz="UTC")
        n_inv = pit_check.assert_pit_invariance(dg, ["injury_burden"], "final", p2, cfg.asof, T, seed=i, injuries=(st, rows))
        n_rep = pit_check.assert_replay_invariance(dg, ["injury_burden"], "final", p2, cfg.asof, T, injuries=(st, rows))
        moved = pit_check.assert_harness_is_sensitive(dg, ["injury_burden"], "final", p2, cfg.asof, T, seed=i, injuries=(st, rows))
        harness[str(T.date())] = {"invariance_rows": n_inv, "replay_rows": n_rep, "sensitivity_moved": moved}
    out["harness"] = harness

    # 3. every cutoff moved 54 hours earlier, on the real rows (which are known before the real cutoff)
    H54 = pd.Timedelta(hours=54)
    dg_e = dg.copy()
    dg_e["cutoff_final_utc"] = dg_e["cutoff_final_utc"] - H54
    early_base = injury_burden(_ctx(dg_e, p2, cfg, (st, rows)))
    ce = dg_e[["game_id", "cutoff_final_utc"]].rename(columns={"cutoff_final_utc": "cut"})
    r = rows.drop(columns=["cutoff_utc"], errors="ignore").merge(ce, on="game_id", validate="m:1")
    after = (r["known_at"] >= r["cut"]).to_numpy()
    r = r.drop(columns=["cut"])
    scr = r.copy()
    scr.loc[after, "report_status"], scr.loc[after, "position_group"] = "OUT", "OL"
    unchanged_scr = _same(injury_burden(_ctx(dg_e, p2, cfg, (st, scr))), early_base)
    unchanged_del = _same(injury_burden(_ctx(dg_e, p2, cfg, (st, r[~after]))), early_base)
    neg = r.copy()
    neg.loc[~after, "report_status"], neg.loc[~after, "position_group"] = "OUT", "OL"
    moved_neg = not _same(injury_burden(_ctx(dg_e, p2, cfg, (st, neg))), early_base)
    out["early_cutoff_54h"] = {"rows_between": int(after.sum()), "rows_before": int((~after).sum()), "scrambled_unchanged": unchanged_scr,
                               "deleted_unchanged": unchanged_del, "negative_control_moved": moved_neg}
    if not (unchanged_scr and unchanged_del and moved_neg and after.sum() > 0):
        raise SystemExit(f"VOID: early-cutoff replay check failed: {out['early_cutoff_54h']}")
    return out


def era_diagnostic(df: pd.DataFrame, spec, walked: pd.DataFrame) -> dict:
    """A1.4, reported only: refit C per fold exactly as the walk does (non-tie rows of earlier seasons), check the refit reproduces the walk's
    predictions, and report the standardised coefficients of the value and missing-indicator columns. Uses no other model."""
    d = df[df["tie"] == 0]
    feats = list(spec.features)
    out = {}
    for s in sorted(walked["season"].unique()):
        train, test = d[d["season"] < s], d[d["season"] == s]
        m = spec.build()
        m.fit(train[feats], train["home_win"])
        w = walked[walked["season"] == s].set_index("game_id")["p"]
        p = pd.Series(m.predict_proba(test[feats])[:, 1], index=test["game_id"].to_numpy()).reindex(w.index)
        names = list(m[:-1].get_feature_names_out(feats))
        coef = dict(zip(names, m[-1].coef_[0].tolist()))
        out[int(s)] = {"reproduces_walk_max_abs_diff": float(np.max(np.abs(p.to_numpy() - w.to_numpy()))),
                       "coef": {k: v for k, v in coef.items() if "inj_burden" in k}, "n_train_with_injury_values":
                       int(train[list(COLUMNS)].notna().all(axis=1).sum())}
    return out


def main() -> dict:
    cfg = load_config()
    p2, p3 = load_phase2_config(cfg.paths.root / "config" / "phase2.toml"), load_phase3_config()
    dg, tg = RS.load_inputs(cfg)
    qg, inj = QS.load_qb_inputs(cfg)
    replay = replay_checks(cfg, p2, dg, inj)
    print("replay checks passed:", json.dumps(replay, default=str))

    tok = S.authorize(cfg, p2, p3, "tune", reason="R2 (pre-registered): non-quarterback injury burden; K = 1 candidate "
                                                    "(B0+F1+injury_burden) against the frozen shadow B0+F1; tune 2009-2015 only")
    assert tok is not None
    run_id = uuid.uuid4().hex[:12]
    family = ("F1_score_ridge", "R2_injury_burden")
    fn = P2S.make_frame_fn(cfg, p2, dg, tg, family, last_season=LAST, qb_game=qg, injuries=inj)
    df, fhash = fn("final", PHASE1_RULE)
    assert int(df["season"].max()) <= LAST
    tune = df[(df["season"] >= 2009) & (df["tie"] == 0)].set_index("game_id")
    cov_frame = coverage(tune[list(COLUMNS)], tune["season"].astype("int64"))
    check_coverage(cov_frame, "walked frame, tune non-tie games")
    specs = {"B0": G.b0(), "B0+F1": G.with_groups("score_ridge"), CAND: G.with_groups("score_ridge", "injury_burden")}
    w = P2S.walk_models(df, specs, "tune", cfg, p2, "R2 (pre-registered) injury burden on the tune window", regression=False)
    preds = {k: v.sort_values("game_id").reset_index(drop=True) for k, v in w.cls.items()}
    ids = preds["B0"]["game_id"].to_numpy()
    for k, v in preds.items():
        assert (v["game_id"].to_numpy() == ids).all(), k
    repro = {}
    for k, pat in SAVED.items():
        f = sorted(glob.glob(str(ROOT / "data" / "runs" / "phase2" / pat)))
        assert len(f) == 1, (k, f)
        saved = pd.read_csv(f[0]).sort_values("game_id").reset_index(drop=True)
        assert (saved["game_id"].to_numpy() == ids).all(), k
        repro[k] = float(np.max(np.abs(saved["p"].to_numpy(float) - preds[k]["p"].to_numpy(float))))
    if max(repro.values()) > 1e-9:
        raise SystemExit(f"VOID: the reference walks do not reproduce the saved Phase 2 files: {repro}")

    probs = {k: preds[k]["p"].to_numpy(float) for k in preds}
    y = preds["B0"]["y"].to_numpy(float)
    season = preds["B0"]["season"].to_numpy()
    groups = np.array([f"{a}-{b}" for a, b in zip(season, preds["B0"]["week"])])
    ll = {k: logloss_per_game(y, p) for k, p in probs.items()}
    out = {"run_id": run_id, "frame_hash": fhash, "n_games": int(len(y)), "reproduction_max_abs_diff": repro, "replay_checks": replay,
           "coverage_walked_frame": cov_frame, "models": {}}
    for k, p in probs.items():
        cr = SU.model_pick_credit(y.astype(bool), p)
        vs_f1, vs_b0 = ll[k] - ll["B0+F1"], ll[k] - ll["B0"]
        per_season = {int(s): float(vs_f1[season == s].mean()) for s in sorted(set(season.tolist()))}
        m = {"logloss": float(ll[k].mean()), "accuracy": float(cr.mean()), "brier": float(brier_per_game(y, p).mean()),
             "calibration": calibration_slope_intercept(y, p),
             "minus_F1_logloss": mean_ci(vs_f1, groups, n_boot=N_BOOT, level=0.95, seed=SEED),
             "minus_B0_logloss": mean_ci(vs_b0, groups, n_boot=N_BOOT, level=0.95, seed=SEED + 1),
             "minus_F1_per_season": per_season}
        if k == CAND:
            boots = bootstrap_means(vs_f1, groups, N_BOOT, SEED)
            m["season_wins"] = [s for s, v in per_season.items() if v < -TIE_TOL]
            m["season_ties"] = [s for s, v in per_season.items() if abs(v) <= TIE_TOL]
            m["season_losses"] = [s for s, v in per_season.items() if v > TIE_TOL]
            m["rule_b_wins_2011_2015"] = int(sum(per_season[s] < -TIE_TOL for s in RULE_B_SEASONS))
            m["season_share_better_than_F1_strict_reported_only"] = float(season_improvement_share(vs_f1, season))
            m["one_sided_p_vs_F1"] = float(np.mean(boots >= 0))
            m["promising"] = bool(m["one_sided_p_vs_F1"] < 0.05 and m["rule_b_wins_2011_2015"] >= RULE_B_MIN_WINS)
        out["models"][k] = m
    out["decision"] = {"promising": [CAND] if out["models"][CAND]["promising"] else [],
                       "rule": "(a) one-sided p of (C - B0+F1) < 0.05 over all tune games AND (b) C better than B0+F1 (season mean < -1e-9) "
                               "in >= 4 of the 5 seasons 2011-2015 (pre-registered K = 1; rule (b) and ties per amendment A1)"}
    out["era_diagnostic_not_decisional"] = era_diagnostic(df, specs[CAND].classifier(), preds[CAND])
    before = P3S.total_variants(cfg)
    P3S.log_variants(cfg, {"kind": "r2_injury_burden", "stage": "r2", "n_variants": 1, "cumulative_before": before, "windows": ["tune"],
                           "note": "R2 pre-registered: B0+F1+injury_burden; B0 and B0+F1 re-walked only to check reproduction (0 new)",
                           "run_id": run_id})
    out["variants_cumulative_after"] = before + 1
    (HERE / "injury_burden.json").write_text(json.dumps(out, indent=1, default=float))
    pd.DataFrame({"game_id": ids, "season": season, "y": y, **probs}).to_csv(HERE / "injury_burden_per_game.csv.gz", index=False)
    S.record_completed(cfg, p3, window="tune", comparison=None, run_id=run_id)
    return out


if __name__ == "__main__":
    o = main()
    print("run", o["run_id"], "repro", o["reproduction_max_abs_diff"], "coverage", o["share_of_games_with_both_sides_known"])
    for k, m in o["models"].items():
        a, b = m["minus_F1_logloss"], m["minus_B0_logloss"]
        print(f"{k:24s} ll {m['logloss']:.4f} acc {m['accuracy']:.4f} | vs F1 {a['value']:+.4f} ({a['ci_low']:+.4f},{a['ci_high']:+.4f}) "
              f"wins {m.get('season_wins')} ties {m.get('season_ties')} p1 {m.get('one_sided_p_vs_F1')} | vs B0 {b['value']:+.4f} ({b['ci_low']:+.4f},{b['ci_high']:+.4f})")
    print("decision", o["decision"])
    for s, v in o["era_diagnostic_not_decisional"].items():
        print("era diagnostic", s, v)
