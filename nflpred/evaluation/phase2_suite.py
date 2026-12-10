"""Phase 2 screening suite: B0 against B0 + one feature group, with family-wise inference.

Protocol (docs/PHASE2_PLAN.md, section 8). All K comparisons share the same games, the same walk-forward training rows
(missing values are modelled by median imputation plus a missingness indicator learned on the training rows only, never
zero) and the same cluster-bootstrap resamples.

  1. TUNE window (2009-2015): per-game log-loss differences d_k = loss(B0 + F_k) - loss(B0). Screening pass requires the
     SIMULTANEOUS max-t interval upper bound < 0 AND at least `min_season_consistency` of seasons improved. Holm and
     Westfall-Young max-T adjusted p-values are reported; the naive per-experiment interval is shown for contrast only.
  2. CONFIRM window (2016-2021), only for groups that passed screening: keep requires a negative point estimate and a
     Holm-adjusted p-value below `holm_alpha` over the set of groups that passed screening.
  3. Everything else is reported as "not demonstrated". The number of variants ever tried is appended to a log.

Groups tagged `instrument_lookahead_possible` (EPA/CPOE derived) are labelled as such in every table; they are called
"demonstrated" only when the score-based group F1 also improves (negative point estimate) in the same windows.

Secondary, never used for decisions: margin RMSE, calibration slope/intercept, early-cutoff paired comparison, the
score-availability sensitivity study, era persistence, and the v0 / v0-honest reference benchmarks.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ..config import Config
from ..features import labels, pit, registry
from ..features.availability import PHASE1_RULE, ScoreRule
from ..features.config import Phase2Cfg
from ..models import game_model as G
from ..provenance import environment_info, git_info, utc_now_iso
from ..tracking import new_run_id, write_record
from . import metrics as M
from .bootstrap import mean_ci
from .calibration import calibration_slope_intercept
from .multiplicity import FamilyResult, analyze_family, screening_table, season_improvement_share
from .phase2_splits import authorize_window
from .regression import squared_error_per_game, walk_forward_regression
from .runner import cluster_keys, save_predictions, summarize
from .walkforward import walk_forward

BASE = "B0"
LOOKAHEAD = "instrument_lookahead_possible"
FrameFn = Callable[[str, ScoreRule], "tuple[pd.DataFrame, str]"]       # (cutoff, rule) -> (labelled frame, content hash)


class FamilyIncomplete(RuntimeError):
    """The declared screening family cannot be run in full: running part of it would change K after the fact."""


def group_of(fid: str) -> str:
    return fid.split("_", 1)[1]


def require_complete_family(family: tuple[str, ...]) -> None:
    known = registry.all_groups()
    missing = [f for f in family if group_of(f) not in G.GROUP_FEATURES or group_of(f) not in known]
    if missing:
        raise FamilyIncomplete(f"screening family has {len(family)} comparisons but {missing} have no implemented group yet; "
                               "the family is screened as a whole or not at all")


# ------------------------------------------------------------------ frames and walks
def build_frame(cfg: Config, p2: Phase2Cfg, dim_game: pd.DataFrame, team_game: pd.DataFrame, *, cutoff: str, last_season: int,
                groups: list[str], rule: ScoreRule = PHASE1_RULE, qb_game: pd.DataFrame | None = None,
                injuries: dict | None = None) -> tuple[pd.DataFrame, str]:
    """Labelled feature frame for every played game through `last_season`. Later seasons are not even loaded, so nothing
    after the window can reach a feature (replay invariance is tested separately). `injuries` maps cutoff -> (status, rows)."""
    dg = dim_game[dim_game["season"].astype("int64") <= last_season]
    keep = dg["game_id"]
    tg = team_game[team_game["game_id"].isin(keep)]
    qg = None if qb_game is None else qb_game[qb_game["game_id"].isin(keep)]
    inj = None
    if injuries is not None:
        st, rows = injuries[cutoff]
        inj = (st[st["game_id"].isin(keep)], rows[rows["game_id"].isin(keep)])
    ff = pit.build_frame(pit.make_context(dg, cutoff, p2, cfg.asof, rule, team_game=tg, qb_game=qg, injuries=inj), list(groups))
    return labels.attach_labels(ff.df, dg), ff.content_hash()


def make_frame_fn(cfg: Config, p2: Phase2Cfg, dim_game: pd.DataFrame, team_game: pd.DataFrame, family: tuple[str, ...], *,
                  last_season: int | None = None, qb_game: pd.DataFrame | None = None, injuries: dict | None = None) -> FrameFn:
    """Frame factory over the Phase 1 tables (memoised per cutoff and availability rule). Seasons after the confirm window are never loaded."""
    groups = ["elo", "context"] + [group_of(f) for f in family]
    last = p2.window("confirm")[1] if last_season is None else last_season
    cache: dict = {}

    def fn(cutoff: str, rule: ScoreRule):
        if (cutoff, rule) not in cache:
            cache[(cutoff, rule)] = build_frame(cfg, p2, dim_game, team_game, cutoff=cutoff, last_season=last, groups=groups, rule=rule,
                                                qb_game=qb_game, injuries=injuries)
        return cache[(cutoff, rule)]
    return fn


def permute_labels(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Placebo: shuffle the margin within each season, so features carry no information about the outcome. The permutation of a
    season depends only on (seed, season, sorted game ids), so frames with different row orders but the same games agree."""
    out = df.copy()
    for season, idx in out.groupby("season").groups.items():
        idx = np.asarray(idx)
        order = idx[np.argsort(out.loc[idx, "game_id"].to_numpy(), kind="stable")]
        perm = np.random.default_rng([seed, int(season)]).permutation(len(order))
        out.loc[order, "margin"] = out.loc[order, "margin"].to_numpy()[perm]
    out["home_win"] = (out["margin"] > 0).astype("float64")
    out["tie"] = (out["margin"] == 0).astype("float64")
    return out


@dataclass
class Walked:
    window: str
    cutoff: str
    cls: dict[str, pd.DataFrame]          # label -> classifier predictions (game_id, season, week, y, p)
    reg: dict[str, pd.DataFrame]          # label -> margin predictions (game_id, season, week, y, yhat, sigma)
    scored: object


def walk_models(df: pd.DataFrame, specs: dict[str, G.LadderSpec], window: str, cfg: Config, p2: Phase2Cfg, reason: str, *,
                cutoff: str = "final", regression: bool = True) -> Walked:
    scored = authorize_window(cfg, p2, window, reason)
    cls = {k: walk_forward(df, s.classifier(), scored) for k, s in specs.items()}
    reg = {k: walk_forward_regression(df, s.regression(), scored) for k, s in specs.items()} if regression else {}
    return Walked(window, cutoff, cls, reg, scored)


def _same_games(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return len(a) == len(b) and bool((a["game_id"].to_numpy() == b["game_id"].to_numpy()).all())


def _aligned(preds: dict[str, pd.DataFrame], base: str, names: list[str]):
    b = preds[base]
    for n in names:
        if not _same_games(preds[n], b):
            raise ValueError(f"{n} was not scored on exactly the games of {base}: comparisons need identical game sets")
    return b


def logloss_diffs(preds: dict[str, pd.DataFrame], base: str, names: list[str]):
    b = _aligned(preds, base, names)
    lb = M.logloss_per_game(b["y"], b["p"])
    diffs = {n: M.logloss_per_game(preds[n]["y"], preds[n]["p"]) - lb for n in names}
    return diffs, cluster_keys(b), b["season"].to_numpy(), b


# ------------------------------------------------------------------ the screening and the confirmation
@dataclass
class Screen:
    table: pd.DataFrame
    family: FamilyResult
    per_season: pd.DataFrame
    n_games: int
    base_logloss: float


def screen(w: Walked, family_labels: list[str], p2: Phase2Cfg, cfg: Config, *, seed: int | None = None) -> Screen:
    inf = p2.inference
    diffs, groups, seasons, b = logloss_diffs(w.cls, BASE, family_labels)
    res = analyze_family(diffs, groups, level=float(inf["ci_level"]), n_boot=int(inf["bootstrap_n"]), seed=cfg.evaluation.seed if seed is None else seed)
    t = screening_table(res, diffs, seasons, min_season_share=float(inf["min_season_consistency"]))
    ps = pd.DataFrame({n: pd.Series(d).groupby(seasons).mean() for n, d in diffs.items()}).T
    ps.columns = [str(c) for c in ps.columns]
    return Screen(t, res, ps, len(b), float(M.logloss_per_game(b["y"], b["p"]).mean()))


def confirm(w: Walked, candidates: list[str], p2: Phase2Cfg, cfg: Config, *, seed: int | None = None) -> Screen:
    """Keep = negative point estimate AND Holm-adjusted p < alpha over the groups that passed screening."""
    inf = p2.inference
    diffs, groups, seasons, b = logloss_diffs(w.cls, BASE, list(candidates))
    res = analyze_family(diffs, groups, level=float(inf["ci_level"]), n_boot=int(inf["bootstrap_n"]), seed=cfg.evaluation.seed if seed is None else seed)
    t = res.to_frame()
    t["season_share"] = [season_improvement_share(diffs[n], seasons) for n in res.names]
    t["keep"] = (t["diff"] < 0) & (t["p_holm"] < float(inf["holm_alpha"]))
    ps = pd.DataFrame({n: pd.Series(d).groupby(seasons).mean() for n, d in diffs.items()}).T
    ps.columns = [str(c) for c in ps.columns]
    return Screen(t, res, ps, len(b), float(M.logloss_per_game(b["y"], b["p"]).mean()))


def margin_secondary(w: Walked, names: list[str], p2: Phase2Cfg, cfg: Config) -> pd.DataFrame:
    """Margin RMSE of B0 and the change in squared error per candidate. Secondary and unadjusted: never used to keep or drop."""
    b = _aligned(w.reg, BASE, names)
    se_b = squared_error_per_game(b)
    rows = [{"model": BASE, "rmse": float(np.sqrt(se_b.mean())), "sq_err_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}]
    for n in names:
        d = squared_error_per_game(w.reg[n]) - se_b
        ci = mean_ci(d, cluster_keys(b), n_boot=int(p2.inference["bootstrap_n"]), level=float(p2.inference["ci_level"]), seed=cfg.evaluation.seed)
        rows.append({"model": n, "rmse": float(np.sqrt(squared_error_per_game(w.reg[n]).mean())), "sq_err_diff": ci["value"],
                     "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]})
    return pd.DataFrame(rows).set_index("model")


def calibration_table(w: Walked, names: list[str]) -> pd.DataFrame:
    rows = {}
    for n in names:
        p = w.cls[n]
        rows[n] = {"logloss": float(M.logloss_per_game(p["y"], p["p"]).mean()), "ece": M.expected_calibration_error(p["y"], p["p"]),
                   **calibration_slope_intercept(p["y"], p["p"])}
    return pd.DataFrame(rows).T


def missingness_table(df: pd.DataFrame, family: tuple[str, ...], seasons: list[int]) -> pd.DataFrame:
    """Share of the evaluated games whose group columns are missing (they are imputed with an indicator, never zero-filled)."""
    d = df[df["season"].isin(seasons) & (df["tie"] == 0)]
    return pd.DataFrame({fid: {"n": int(len(d)), "share_any_missing": float(d[list(G.GROUP_FEATURES[group_of(fid)])].isna().any(axis=1).mean())}
                         for fid in family if group_of(fid) in G.GROUP_FEATURES}).T


def era_table(per_season: dict[str, pd.DataFrame], family: tuple[str, ...], registry_tags: dict[str, tuple]) -> pd.DataFrame:
    """Per-season log-loss change vs B0 for the instrument-tagged groups next to the score-based group F1 (negative = better).
    A gain of a tagged group that F1 does not share, or that appears only in later seasons, is the signature of the
    instrument-lookahead concern in docs/EPA_MEASUREMENT.md."""
    f1 = next((f for f in family if group_of(f) == "score_ridge"), None)
    rows = []
    for win, ps in per_season.items():
        for fid in family:
            tagged = LOOKAHEAD in registry_tags.get(group_of(fid), ())
            if not (tagged or fid == f1) or fid not in ps.index:
                continue
            for season, v in ps.loc[fid].items():
                rows.append({"window": win, "group": fid, "tagged": tagged, "season": int(season), "logloss_change": float(v),
                             "f1_change": float(ps.loc[f1, season]) if f1 in ps.index else np.nan})
    return pd.DataFrame(rows)


def corroboration(kept: list[str], family: tuple[str, ...]) -> dict:
    """An instrument-tagged (EPA/CPOE-derived) group may be called 'demonstrated' only if the score-based group F1 itself survives
    screening AND confirmation. A merely negative point estimate for F1 is not evidence (noise gives one about a quarter of the
    time), so it does not count."""
    f1 = next((f for f in family if group_of(f) == "score_ridge"), None)
    return {"score_counterpart_kept": bool(f1 is not None and f1 in kept), "score_counterpart": f1}


# ------------------------------------------------------------------ reference benchmarks, early cutoff, availability sensitivity
def reference_models(v0_frame: pd.DataFrame, w_ref: str, cfg: Config, p2: Phase2Cfg, b0_pred: pd.DataFrame) -> pd.DataFrame:
    """v0 (actual starters: oracle information), v0-honest (carry-forward starters) and base rate on the same games as B0."""
    from ..models import baseline_v0 as v0
    from ..models import v0_honest
    scored = authorize_window(cfg, p2, w_ref, "reference benchmarks on the window of the ladder")
    specs = v0.all_specs(v0_frame.columns)
    honest = v0_honest.honest_frame(v0_frame)
    hspecs = v0_honest.honest_specs(honest.columns)
    runs = {"base_rate": walk_forward(v0_frame, v0.base_rate_spec(), scored),
            "v0_elo (flags use ACTUAL starter)": walk_forward(v0_frame, specs["v0_elo_logreg"], scored),
            "v0_elo+qb (ACTUAL starter: oracle ceiling)": walk_forward(v0_frame, specs["v0_elo+qb_logreg"], scored),
            "v0-honest elo+qb (carry-forward starter)": walk_forward(honest, hspecs["v0honest_elo+qb_logreg"], scored)}
    rows = {}
    lb_full = pd.Series(M.logloss_per_game(b0_pred["y"], b0_pred["p"]), index=b0_pred["game_id"].to_numpy())
    for name, p in runs.items():
        common = p[p["game_id"].isin(b0_pred["game_id"])]
        lb = lb_full.reindex(common["game_id"]).to_numpy()
        ll = M.logloss_per_game(common["y"], common["p"])
        ci = mean_ci(ll - lb, cluster_keys(common), n_boot=int(p2.inference["bootstrap_n"]), level=float(p2.inference["ci_level"]), seed=cfg.evaluation.seed)
        rows[name] = {"n": len(common), "logloss": float(ll.mean()), "minus_B0": ci["value"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                      "accuracy": float(M.correct_per_game(common["y"], common["p"]).mean())}
    rows["B0 (point-in-time)"] = {"n": len(b0_pred), "logloss": float(lb_full.mean()), "minus_B0": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                                  "accuracy": float(M.correct_per_game(b0_pred["y"], b0_pred["p"]).mean())}
    return pd.DataFrame(rows).T


def early_vs_final(final: Walked, early: Walked, names: list[str], p2: Phase2Cfg, cfg: Config) -> pd.DataFrame:
    """Paired cost of the earlier information cutoff: loss(early) - loss(final) on the same games (positive = early is worse)."""
    rows = {}
    for n in names:
        a, b = early.cls[n], final.cls[n]
        if not _same_games(a, b):
            raise ValueError("early and final cutoffs must score the same games")
        d = M.logloss_per_game(a["y"], a["p"]) - M.logloss_per_game(b["y"], b["p"])
        ci = mean_ci(d, cluster_keys(a), n_boot=int(p2.inference["bootstrap_n"]), level=float(p2.inference["ci_level"]), seed=cfg.evaluation.seed)
        rows[n] = {"logloss_final": float(M.logloss_per_game(b["y"], b["p"]).mean()), "logloss_early": float(M.logloss_per_game(a["y"], a["p"]).mean()),
                   "early_minus_final": ci["value"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]}
    return pd.DataFrame(rows).T


def score_delay_sensitivity(frame_fn: FrameFn, specs: dict[str, G.LadderSpec], window: str, cfg: Config, p2: Phase2Cfg) -> pd.DataFrame:
    """Early cutoff only (at the final cutoff nothing is stale). Moves ONLY the score tier to game end + d hours."""
    rows = {}
    base_pred = None
    for rule in [PHASE1_RULE] + [ScoreRule(float(h)) for h in p2.score_delays]:
        df, _ = frame_fn("early", rule)
        w = walk_models(df, specs, window, cfg, p2, f"score-availability sensitivity ({rule.name})", cutoff="early", regression=False)
        if base_pred is None:
            base_pred = w
        for n in specs:
            d = M.logloss_per_game(w.cls[n]["y"], w.cls[n]["p"]) - M.logloss_per_game(base_pred.cls[n]["y"], base_pred.cls[n]["p"])
            ci = mean_ci(d, cluster_keys(w.cls[n]), n_boot=int(p2.inference["bootstrap_n"]), level=float(p2.inference["ci_level"]), seed=cfg.evaluation.seed)
            rows[(rule.name, n)] = {"logloss": float(M.logloss_per_game(w.cls[n]["y"], w.cls[n]["p"]).mean()), "minus_phase1_rule": ci["value"],
                                    "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]}
    out = pd.DataFrame(rows).T
    out.index.names = ["score_rule", "model"]
    return out


# ------------------------------------------------------------------ records and the variants counter
def log_variants(cfg: Config, entry: dict) -> Path:
    """Append-only count of every variant ever scored (R2: the number of experiments is part of the evidence)."""
    path = cfg.paths.experiments / "phase2" / "variants_log.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps({"ts": utc_now_iso(), **entry}, sort_keys=True) + "\n")
    return path


def total_variants(cfg: Config) -> int:
    path = cfg.paths.experiments / "phase2" / "variants_log.jsonl"
    return sum(json.loads(line)["n_variants"] for line in path.read_text().splitlines() if line.strip()) if path.exists() else 0


def log_model_runs(cfg: Config, p2: Phase2Cfg, w: Walked, specs: dict[str, G.LadderSpec], frame_hash: str, tags: dict[str, tuple[str, ...]]) -> list[Path]:
    paths = []
    git = git_info(cfg.paths.root)
    for label, pred in w.cls.items():
        s = specs[label]
        cs = s.classifier()
        run_id = new_run_id(cs.name, s.spec_hash(), f"{w.window}-{w.cutoff}")
        rec = {"run_id": run_id, "kind": "phase2_ladder", "created_at": utc_now_iso(), "window": w.window, "cutoff": w.cutoff,
               "purpose": w.scored.purpose, "reason": w.scored.reason, "seasons": list(w.scored.seasons),
               "model": cs.describe(), "model_hash": cs.spec_hash(), "ladder_hash": s.spec_hash(), "groups": list(s.groups),
               "group_tags": {g: list(tags.get(g, ())) for g in s.groups}, "independent_of_market": True, "diagnostic_only": s.diagnostic_only,
               "frame_hash": frame_hash, "phase2_config_hash": p2.hash(), "config_hash": cfg.hash(), "code": git,
               "environment": environment_info(), "metrics": summarize(pred, cfg)}
        if git["dirty"]:
            rec["warning"] = "code tree was dirty: this run cannot be reproduced from its commit alone"
        rec["predictions_file"] = f"{run_id}.csv.gz"
        save_predictions(pred, cfg.paths.runs / "phase2" / rec["predictions_file"])
        paths.append(write_record(rec, cfg.paths.experiments / "phase2" / "runs"))
    return paths


# ------------------------------------------------------------------ orchestration
def run_screening(cfg: Config, p2: Phase2Cfg, frame_fn: FrameFn, *, family: tuple[str, ...] | None = None, v0_frame: pd.DataFrame | None = None,
                  placebo_seed: int | None = None, log: bool = True, secondary: bool = True) -> dict:
    """The whole protocol. `frame_fn(cutoff, rule)` supplies labelled frames (the CLI builds them from Phase 1 tables).
    placebo_seed: shuffle the outcomes within season first; a sound pipeline must then keep nothing."""
    family = tuple(family) if family is not None else p2.screening_family
    require_complete_family(family)
    tags = {n: s.tags for n, s in registry.all_groups().items()}
    fam_specs = G.family_specs(family)                                   # fid -> B0 + that group
    specs = {BASE: G.b0(), **fam_specs}
    final_df, fhash = frame_fn("final", PHASE1_RULE)
    if placebo_seed is not None:
        final_df = permute_labels(final_df, placebo_seed)
        v0_frame = None if v0_frame is None else permute_labels(v0_frame, placebo_seed)
    miss = missingness_table(final_df, family, p2.seasons("tune"))

    out: dict = {"family": family, "K": len(family), "placebo": placebo_seed is not None, "frame_hash": fhash, "tags": {f: tags.get(group_of(f), ()) for f in family},
                 "missingness_tune": miss}
    w_tune = walk_models(final_df, specs, "tune", cfg, p2, "Phase 2 screening of the declared family on the tune window")
    sc_tune = screen(w_tune, list(family), p2, cfg)
    out["tune"] = sc_tune
    out["calibration_tune"] = calibration_table(w_tune, [BASE] + list(family))
    out["margin_tune"] = margin_secondary(w_tune, list(family), p2, cfg)
    passed = [f for f in family if bool(sc_tune.table.loc[f, "pass"])]
    out["passed_screening"] = passed
    walks = {"tune": w_tune}
    sc_conf = None
    if passed:
        w_conf = walk_models(final_df, {k: specs[k] for k in [BASE] + passed}, "confirm", cfg, p2, "Phase 2 confirmation of groups that passed screening")
        sc_conf = confirm(w_conf, passed, p2, cfg)
        out["confirm"], walks["confirm"] = sc_conf, w_conf
        out["kept"] = [f for f in passed if bool(sc_conf.table.loc[f, "keep"])]
        out["margin_confirm"] = margin_secondary(w_conf, passed, p2, cfg)
        out["calibration_confirm"] = calibration_table(w_conf, [BASE] + passed)
    else:
        out["kept"] = []
    out["corroboration"] = corroboration(out["kept"], family)
    out["era"] = era_table({"tune": sc_tune.per_season, **({"confirm": sc_conf.per_season} if sc_conf is not None else {})}, family, tags)
    if secondary:
        if v0_frame is not None:
            out["reference_tune"] = reference_models(v0_frame, "tune", cfg, p2, w_tune.cls[BASE])
            if "confirm" in walks:
                out["reference_confirm"] = reference_models(v0_frame, "confirm", cfg, p2, walks["confirm"].cls[BASE])
        early_df, _ = frame_fn("early", PHASE1_RULE)
        if placebo_seed is not None:
            early_df = permute_labels(early_df, placebo_seed)
        w_early = walk_models(early_df, specs, "tune", cfg, p2, "early-cutoff secondary comparison", cutoff="early", regression=False)
        out["early_vs_final_tune"] = early_vs_final(w_tune, w_early, [BASE] + list(family), p2, cfg)
        if placebo_seed is None:
            sens_specs = {BASE: specs[BASE], **{k: v for k, v in fam_specs.items() if group_of(k) == "score_ridge"}}
            out["score_delay_sensitivity"] = score_delay_sensitivity(frame_fn, sens_specs, "tune", cfg, p2)
    if log and placebo_seed is None:
        out["run_records"] = [str(p) for w in walks.values() for p in log_model_runs(cfg, p2, w, specs, fhash, tags)]
    n_variants = len(family) + 1 + (len(out["passed_screening"]) if passed else 0)
    if log:
        log_variants(cfg, {"stage": "screening", "kind": "placebo" if placebo_seed is not None else "family_screen", "n_variants": n_variants,
                           "family_size_K": len(family), "windows": list(walks), "phase2_config_hash": p2.hash(), "frame_hash": fhash})
    out["variants_total_logged"] = total_variants(cfg) if log else None
    return out


# ------------------------------------------------------------------ report
def _fmt_table(df: pd.DataFrame, floats: int = 4) -> str:
    cols = list(df.columns)
    idx = df.index.names if df.index.nlevels > 1 else [df.index.name or ""]
    head = "| " + " | ".join([*map(str, idx), *cols]) + " |\n|" + "---|" * (len(idx) + len(cols))
    rows = []
    for k, r in df.iterrows():
        key = list(k) if isinstance(k, tuple) else [k]
        cells = [(f"{v:.{floats}f}" if isinstance(v, (float, np.floating)) else str(v)) for v in r.tolist()]
        rows.append("| " + " | ".join([*map(str, key), *cells]) + " |")
    return head + "\n" + "\n".join(rows)


def render_markdown(res: dict, p2: Phase2Cfg) -> str:
    inf = p2.inference
    L = [f"# Phase 2 screening of the declared family (K = {res['K']}){' - PLACEBO RUN, outcomes shuffled within season' if res['placebo'] else ''}", "",
         f"Base B0 = v0 schedule context + Elo difference (no quarterback term). Each group is added alone to B0. Primary metric: per-game log loss, "
         f"lower is better; differences are candidate - B0 (negative = better). Frame hash {res['frame_hash']}; config hash {p2.hash()}. "
         f"Cumulative variants logged so far: {res['variants_total_logged']}.", "",
         f"Screening pass (tune window {p2.window('tune')[0]}-{p2.window('tune')[1]}): simultaneous {float(inf['ci_level']):.0%} max-t interval upper bound < 0 "
         f"AND >= {float(inf['min_season_consistency']):.0%} of seasons improved. Keep (confirm window {p2.window('confirm')[0]}-{p2.window('confirm')[1]}): "
         f"negative point estimate AND Holm-adjusted p < {float(inf['holm_alpha'])} over the groups that passed screening.", ""]
    t = res["tune"].table.copy()
    t.insert(0, "tag", [", ".join(res["tags"][f]) or "-" for f in t.index])
    L += [f"## Tune window: {res['tune'].n_games} games, B0 log loss {res['tune'].base_logloss:.4f}", "",
          _fmt_table(t[["tag", "diff", "ci_ind_low", "ci_ind_high", "ci_sim_low", "ci_sim_high", "p_raw", "p_holm", "p_maxt", "season_share", "pass", "naive_pass"]]), "",
          f"Simultaneous critical value {res['tune'].family.crit:.3f} (a naive per-experiment interval uses about 1.96). `naive_pass` shows what the individual "
          "intervals would have claimed and is never used to decide.", "",
          "Per-season change in log loss (tune):", "", _fmt_table(res["tune"].per_season), ""]
    L += [f"Groups that passed screening: {res['passed_screening'] or 'none'}.", ""]
    if "confirm" in res:
        c = res["confirm"].table.copy()
        L += [f"## Confirm window: {res['confirm'].n_games} games, B0 log loss {res['confirm'].base_logloss:.4f}", "",
              _fmt_table(c[["diff", "ci_ind_low", "ci_ind_high", "ci_sim_low", "ci_sim_high", "p_raw", "p_holm", "season_share", "keep"]]), "",
              "Per-season change in log loss (confirm):", "", _fmt_table(res["confirm"].per_season), ""]
    L += [f"## Decision: kept = {res['kept'] or 'none'}", "", "| group | decision | note |", "|---|---|---|"]
    for f in res["family"]:
        tagged = LOOKAHEAD in res["tags"][f]
        if f in res["kept"]:
            d = "kept"
            note = ("EPA-instrument group: eligible to be called 'demonstrated' only because the score-based group F1 was also kept"
                    if tagged and res["corroboration"]["score_counterpart_kept"] else
                    "EPA-instrument group NOT corroborated by the score-based group (F1 was not kept): possibly contaminated by the retroactively "
                    "regenerated EPA instrument, not definitive evidence" if tagged else "")
        elif f in res["passed_screening"]:
            d, note = "passed screening, failed confirmation", ""
        else:
            d, note = "not demonstrated", ""
        L.append(f"| {f} | {d} | {note} |")
    L += ["", "## Missing values among the evaluated tune games (imputed with an indicator, never zero-filled)", "", _fmt_table(res["missingness_tune"], 4), ""]
    L += ["## Secondary (never used to decide)", "", "Margin RMSE and change in squared error vs B0, tune window (unadjusted intervals):", "", _fmt_table(res["margin_tune"]), "",
          "Calibration of the win probabilities, tune window (slope 1 / intercept 0 = calibrated):", "", _fmt_table(res["calibration_tune"]), ""]
    for key, title in (("reference_tune", "Reference benchmarks, tune window (v0 uses the ACTUAL starter and is therefore an oracle ceiling)"),
                       ("reference_confirm", "Reference benchmarks, confirm window"),
                       ("early_vs_final_tune", "Early cutoff (Tuesday 09:00 ET) minus final cutoff (kickoff - 90 min), same games, tune window"),
                       ("score_delay_sensitivity", "Score-availability sensitivity at the early cutoff (only the score tier moves; stats tier keeps the Phase 1 rule)")):
        if key in res:
            L += [f"### {title}", "", _fmt_table(res[key]), ""]
    if len(res["era"]):
        L += ["### Era persistence of instrument-tagged groups next to the score-based group (per-season log-loss change vs B0)", "", _fmt_table(res["era"]), ""]
    return "\n".join(L) + "\n"
