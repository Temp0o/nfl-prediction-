"""Tune-window report for G3 (docs/PHASE3_PLAN.md section 14): the market benchmark and the markdown/JSON writers.

The market is read here, after the model's numbers exist, through the token-gated reader, and only to describe how the model compares: never to select,
tune or calibrate anything (plan section 7, last bullet)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from . import market as MK
from . import phase3_suite as P
from .bootstrap import mean_ci
from .metrics import logloss_per_game


def market_benchmark(cfg: Config, scored, per_game: pd.DataFrame, win_p: dict | None, *, n_boot: int, level: float, comparison: str | None = None, candidate: str | None = None) -> dict:
    """Margin vs spread_line, total vs total_line, home/away vs the implied points, win probability vs the de-vigged moneyline, on the games that have the line.
    `per_game` needs game_id, season, week, margin, total, home_score, away_score, mu_m, mu_t, mu_h, mu_a. Positive `gain` = the model's squared error is lower."""
    lines = MK.market_forecasts(MK.load_market(cfg, scored, comparison=comparison, candidate=candidate))
    d = per_game.merge(lines, on=["game_id"], how="inner", suffixes=("", "_mkt"), validate="1:1")
    out = {"n_games_with_lines": int(len(d)), "n_tune_games": int(len(per_game))}
    groups = (d["season"].astype(str) + "-" + d["week"].astype(str)).to_numpy()
    for name, y, model, mkt in (("margin", d["margin"], d["mu_m"], d["mu_m_mkt"]), ("total", d["total"], d["mu_t"], d["mu_t_mkt"]),
                                ("home", d["home_score"], d["mu_h"], d["mu_h_mkt"]), ("away", d["away_score"], d["mu_a"], d["mu_a_mkt"])):
        ok = np.isfinite(mkt.to_numpy(dtype=float)) & np.isfinite(model.to_numpy(dtype=float))
        y, model, mkt, g = y.to_numpy(float)[ok], model.to_numpy(float)[ok], mkt.to_numpy(float)[ok], groups[ok]
        diff = (y - mkt) ** 2 - (y - model) ** 2
        ci = mean_ci(diff, g, n_boot=n_boot, level=level, seed=P.SEED + 21)
        out[name] = {"n": int(ok.sum()), "rmse_model": float(np.sqrt(np.mean((y - model) ** 2))), "rmse_market": float(np.sqrt(np.mean((y - mkt) ** 2))),
                     "mse_gain_model_vs_market": ci["value"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]}
    if win_p is not None:
        pm = pd.DataFrame({"game_id": win_p["game_id"], "p_model": win_p["p"], "y": win_p["y"], "non_tie": win_p["non_tie"]})       # the study's own order, not per_game's
        w = pm.merge(lines[["game_id", "p_home"]], on="game_id", validate="1:1")
        w = w[w["non_tie"] & w["p_home"].notna()]
        pc = np.clip(w["p_home"].to_numpy(), 1e-6, 1 - 1e-6)
        out["win_probability"] = {"n": int(len(w)), "logloss_model": float(logloss_per_game(w["y"], w["p_model"]).mean()), "logloss_market_devigged": float(logloss_per_game(w["y"], pc).mean())}
    return out


# ------------------------------------------------------------------------------------------------ markdown
def _f(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f"{x:.{nd}f}" if isinstance(x, (float, np.floating)) else str(x))


def table(rows: list[dict], cols: list[str] | None = None, nd: int = 3) -> str:
    if not rows:
        return "(none)\n"
    cols = cols or list(rows[0].keys())
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "".join("| " + " | ".join(_f(r.get(c), nd) for c in cols) + " |\n" for r in rows)


def _season_cols(per: dict) -> dict:
    return {f"{s}": v for s, v in per.items()}


def render_tune_report(res: dict, mk: dict | None, meta: dict) -> str:
    """The G3 report. `meta` carries provenance (commit, config hash, variants count, authorisation lines)."""
    L: list[str] = []
    add = L.append
    d = res["distribution"]
    tune = res["tune_seasons"]
    add("# Phase 3 S5: tune-window report (for G3)\n")
    add(f"Tune window {tune[0]}-{tune[-1]} ({res['n_tune_games']} games, final cutoff, playoffs and ties included); warm-up residual-pool seasons {res['pool_seasons'][0]}-{res['pool_seasons'][-1]} "
        "were used as pool members only and are not reported as results. Data were cut at the tune window's last season before anything was built: the confirm window "
        "(2016-2021), validation, the contaminated seasons and the live seasons were not used by any feature, rating, baseline, pool or score in this report.\n")
    add(f"Commit `{(meta.get('git_commit') or 'n/a')[:12]}` (dirty: {meta.get('git_dirty')}), Phase 3 config hash `{meta.get('config_hash')}`, frame hash `{res['frame_hash']}`. "
        f"Variants counter (cumulative, Phase 2 + Phase 3): **{meta.get('variants_total')}**; this study scored {sum(res['variants_counted'].values())} (8 baselines, "
        f"{res['variants_counted']['t1_configs']} T1 configurations, 2 distribution families).\n")
    add(f"**This report is the input to G3. Nothing in the confirm window was scored by this study; `[gates] g3_cleared` is `{meta.get('g3_cleared')}` in the configuration this run read.** "
        "Sign convention for every paired comparison below: a positive gain means the first-named candidate has the LOWER mean squared error (or lower score) than the baseline it is compared with.\n")

    add("## 1. Margin: B0 against the constant\n")
    rows = [{"model": k, "RMSE": v["rmse"], "MAE": v["mae"], **{str(s): r for s, r in v["per_season"].items()}} for k, v in res["margin"].items()]
    add(table(rows))
    g = res["margin_B0_vs_Bm0"]
    add(f"B0 against Bm0, paired: RMSE {_f(g['rmse_cand'])} vs {_f(g['rmse_base'])}; mean squared-error gain {_f(g['mse_gain'])} "
        f"(95% CI {_f(g['mse_gain_ci_low'])} to {_f(g['mse_gain_ci_high'])}); improved in {_f(100 * g['season_share_improved'], 0)}% of tune seasons. "
        f"The Phase 3 B0 walk-forward equals the Phase 2 `walk_forward_regression` to 1e-9: **{res['b0_walk_matches_phase2']}**.\n")
    add(f"T1's own margin (H - A) is a diagnostic only: RMSE {_f(res['t1_margin_diagnostic']['rmse'])}.\n")

    add("## 2. Total: baselines, the T1 grid and the T2 gate\n")
    add(table([{"baseline": k, "RMSE": v["rmse"], "MAE": v["mae"], **{str(s): r for s, r in v["per_season"].items()}} for k, v in res["total_baselines"].items()]))
    add(f"Best baseline on tune: **{res['best_total_baseline']}**.\n")
    gr = sorted(res["t1_grid_table"], key=lambda r: (round(r["rmse"], 6), -r["lam"], -r["half_life_days"]))
    add("T1 grid (24 pre-registered configurations, tune walk-forward total RMSE, best first):\n")
    add(table([{"half-life": r["half_life_days"], "carry": r["season_carry"], "lambda": r["lam"], "RMSE": r["rmse"]} for r in gr], nd=4))
    w = res["t1_winner"]
    add(f"Winner: half-life {w['half_life_days']:.0f} d, carry {w['season_carry']:g}, lambda {w['lam']:g}, RMSE {_f(w['rmse'], 4)}. "
        f"Edges of the grid hit by the winner: {', '.join(res['t1_grid_edges']) or 'none'} (the grid is not extended afterwards).\n")
    t = res["total_t1_vs_best_baseline"]
    add(f"T1 winner against {res['best_total_baseline']}, paired on identical games: RMSE {_f(t['rmse_cand'], 4)} vs {_f(t['rmse_base'], 4)}; mean squared-error gain {_f(t['mse_gain'], 4)} "
        f"(95% CI {_f(t['mse_gain_ci_low'], 4)} to {_f(t['mse_gain_ci_high'], 4)}); improved in {_f(100 * t['season_share_improved'], 0)}% of tune seasons. "
        "The T1 winner was selected on these same seasons, so this gain is optimistic by construction; it is NOT evidence of skill (confirm is).\n")
    gate = res["t2_gate"]
    add(f"**T2 gate:** point estimate favourable = {gate['t1_beats_best_baseline_point_estimate']}, seasons improved {_f(100 * gate['season_share_improved'], 0)}% "
        f"(needs >= {_f(100 * gate['season_share_required'], 0)}%) -> **{'MET' if gate['met'] else 'NOT MET (T2 dropped; totals reported as no demonstrated model skill unless confirm says otherwise)'}**.\n")
    add(f"Total head used by the joint model: **{res['total_head']}**.\n")

    add("## 3. Home and away points\n")
    for side in ("home", "away"):
        add(f"**{side.title()}**:\n\n" + table([{"model": k, "RMSE": v["rmse"]} for k, v in res[f"{side}_baselines"].items()] + [{"model": "joint (T, M)", "RMSE": res[f"{side}_joint"]["rmse"]}]))
        gg = res[f"{side}_joint_vs_best_baseline"]
        add(f"Joint vs {res[f'best_{side}_baseline']}: MSE gain {_f(gg['mse_gain'], 4)} (95% CI {_f(gg['mse_gain_ci_low'], 4)} to {_f(gg['mse_gain_ci_high'], 4)}), improved in {_f(100 * gg['season_share_improved'], 0)}% of seasons.\n")

    add("## 4. Joint predictive distribution: Gaussian against empirical\n")
    add(f"Expanding out-of-sample residual pool, seasons 2003 to S-1 (sizes: {', '.join(f'{s}: {n}' for s, n in res['residual_pool_sizes'].items())}). Energy score: Euclidean norm in points on (M, T), "
        f"{d['draws']} common-random-number draws for the Gaussian, exact for the empirical pool.\n")
    sm = d["summary"]
    add(table([{"family": f, "energy": sm[f]["energy"], "energy (independent comparator)": sm[f]["energy_independent"], "CRPS margin": sm[f]["crps_margin"], "CRPS total": sm[f]["crps_total"]} for f in sm], nd=4))
    ev = d["empirical_vs_gaussian"]
    add(f"Empirical against Gaussian: relative energy-score reduction {_f(100 * ev['relative_energy_reduction'], 2)}% "
        f"(95% CI of the mean difference {_f(ev['diff_ci']['ci_low'], 4)} to {_f(ev['diff_ci']['ci_high'], 4)}); better in {_f(100 * ev['season_share_improved'], 0)}% of seasons; "
        f"CRPS differences (Gaussian minus empirical; positive = empirical better): margin {_f(ev['crps_margin_diff'], 4)}, total {_f(ev['crps_total_diff'], 4)}; "
        f"mean distance of 50/80/90% margin and total coverage from nominal: Gaussian {_f(ev['coverage_distance_gaussian'], 4)}, empirical {_f(ev['coverage_distance_empirical'], 4)}.\n")
    ad = res["adoption_tune"]
    add(f"Tune-stage reading of the adoption rule: gain >= 1%: {ad['meets_gain']}; seasons >= 70%: {ad['meets_season_share']}; CRPS not worse: {ad['crps_not_worse']}; coverage not worse: {ad['coverage_not_worse']}. "
        f"{ad['note']}.\n")
    add("Coverage of central intervals (share of games inside; nominal in the header), by family:\n")
    cov_rows = []
    for f in sm:
        for w in ("margin", "total", "home", "away", "joint"):
            row = {"family": f, "target": w}
            for lvl in d["levels"]:
                c = sm[f]["coverage"][f"{w}_{lvl}"]
                row[f"{int(lvl * 100)}%"] = f"{c['coverage']:.3f} (z {c['z_pooled']:+.1f}{'' if c['pooled_ok'] and c['seasons_ok'] else ' FAIL'})"
            cov_rows.append(row)
    add(table(cov_rows))
    add("z is the pooled distance from nominal in binomial standard errors; FAIL marks a pooled |z| > 2 or any season |z| > 3 (plan 6.4 J1/J2).\n")
    j3 = d["j3"]
    add("Release gate readings on the tune window (confirm is still to come):\n")
    add(f"- J1 (H and A interval coverage): " + "; ".join(f"{f}: {'pass' if all(v['pooled_ok'] and v['seasons_ok'] for w in ('home', 'away') for v in d['j1'][f][w].values()) else 'FAIL'}" for f in d["j1"]))
    add(f"- J2 (joint-region coverage): " + "; ".join(f"{f}: {'pass' if all(v['pooled_ok'] and v['seasons_ok'] for v in d['j2'][f].values()) else 'FAIL'}" for f in d["j2"]))
    add(f"- J3 (dependence-preserving joint vs independent marginals, energy score): " + "; ".join(
        f"{f}: gain {_f(j3[f]['mean_gain'], 4)} ({_f(100 * j3[f]['relative_gain'], 2)}%, 95% CI {_f(j3[f]['ci_low'], 4)} to {_f(j3[f]['ci_high'], 4)}, seasons improved {_f(100 * j3[f]['season_share_improved'], 0)}%) -> {'pass' if j3[f]['point_estimate_ok'] else 'FAIL'}" for f in j3))
    j4 = d["j4"]
    add(f"- J4 (implied cov(H, A) inside the bootstrap CI of the observed): implied {_f(j4['implied_cov_ha'], 2)}, observed {_f(j4['observed_cov_ha'], 2)} (CI {_f(j4['ci_low'], 2)} to {_f(j4['ci_high'], 2)}) -> {'pass' if j4['inside'] else 'FAIL'}\n")

    dep = d["dependence"]
    add("### Dependence of the out-of-sample residuals (tune seasons)\n")
    add(f"- corr(r_M, r_T): {_f(dep['corr_pearson']['value'], 3)} (95% paired-cluster CI {_f(dep['corr_pearson']['ci_low'], 3)} to {_f(dep['corr_pearson']['ci_high'], 3)}); Spearman {_f(dep['corr_spearman'], 3)}")
    add(f"- corr(|r_M|, r_T): {_f(dep['corr_abs_rm_rt']['value'], 3)} (CI {_f(dep['corr_abs_rm_rt']['ci_low'], 3)} to {_f(dep['corr_abs_rm_rt']['ci_high'], 3)}); corr(r_M^2, r_T): {_f(dep['corr_rm2_rt']['value'], 3)} (CI {_f(dep['corr_rm2_rt']['ci_low'], 3)} to {_f(dep['corr_rm2_rt']['ci_high'], 3)})")
    add(f"- share of r_T > 0 when |r_M| is in the top quartile: {_f(dep['share_rt_positive_given_big_abs_rm'], 3)} (overall {_f(dep['share_rt_positive_overall'], 3)})")
    add(f"- corr(r_H, r_A): {_f(dep['corr_home_away']['value'], 3)} (CI {_f(dep['corr_home_away']['ci_low'], 3)} to {_f(dep['corr_home_away']['ci_high'], 3)}); cov(r_H, r_A) {_f(dep['cov_home_away']['value'], 2)}\n")
    if "var_rt_by_predicted_total_tercile" in dep:
        add("Residual variance by predicted-total tercile:\n")
        add(table(dep["var_rt_by_predicted_total_tercile"]))
    if "var_by_week_bucket" in dep:
        add("Residual variance by weeks into the season:\n")
        add(table(dep["var_by_week_bucket"]))

    add("### PIT histograms (share of games per decile of the predictive CDF; flat = 0.100)\n")
    pit_rows = []
    for f in d["pit"]:
        for w, v in d["pit"][f].items():
            pit_rows.append({"family": f, "target": w, **{f"{k + 1}": x for k, x in enumerate(v["hist"])}, "max |dev| (SE)": v["max_abs_dev_se"]})
    add(table(pit_rows, nd=3))
    add("Scores are integers and the forecasts continuous (the empirical CDF is a step function), so mild deviations from flat at the ends are expected; the SE column assumes independent games.\n")
    add("### Against the baselines on equal terms (plan section 7): same families, same kind of out-of-sample residual pool\n")
    et_rows = []
    for name, fams in res["equal_terms"].items():
        for fam, v in fams.items():
            et_rows.append({"comparison": name, "family": fam, "CRPS baseline": v["loss_baseline"], "CRPS candidate": v["loss_candidate"], "gain": v["mean_gain"],
                            "CI low": v["ci_low"], "CI high": v["ci_high"], "gain %": 100 * v["relative_gain"], "seasons improved %": 100 * v["season_share_improved"]})
    add(table(et_rows, nd=4))
    bj = res["baseline_joint"]
    add(f"Joint (M, T) energy score: the model against the baseline pair (Bm0, {bj['mu_t']}) with its own pool, paired on identical games:\n")
    add(table([{"family": f, "energy baseline": v["loss_baseline"], "energy model": v["loss_candidate"], "gain": v["mean_gain"], "CI low": v["ci_low"], "CI high": v["ci_high"], "gain %": 100 * v["relative_gain"],
                "seasons improved %": 100 * v["season_share_improved"]} for f, v in bj["energy_gain_joint_model_vs_baseline"].items()], nd=4))
    add("Positive gain = the candidate scores lower (better). A candidate whose point forecast is the baseline's (for example when T1 does not beat the baseline on tune) shows a gain of exactly zero.\n")

    add("## 5. Win probability\n")
    wp = d["win_probability"]
    rows = [{"model": f"B0 margin head, {f} family", "log loss": wp[f]["logloss"], "Brier": wp[f]["brier"], "calibration slope": wp[f]["calibration"]["slope"], "intercept": wp[f]["calibration"]["intercept"]} for f in wp]
    cb = res["b0_classifier"]
    rows.append({"model": "B0 logistic classifier (Phase 2)", "log loss": cb["logloss"], "Brier": cb["brier"], "calibration slope": cb["calibration"]["slope"], "intercept": cb["calibration"]["intercept"]})
    add(table(rows, nd=4))
    lo, hi = (float(x) for x in meta.get("temperature_band", (0.9, 1.1)))
    sl = wp["gaussian"]["calibration"]["slope"]
    add(f"Temperature rule: a scalar temperature is allowed only if the tune slope is outside [{lo}, {hi}]; the Gaussian-family slope is {_f(sl, 3)} -> **{'temperature NOT needed' if lo <= sl <= hi else 'outside the band: a temperature would be needed and documented as a deviation'}**.\n")

    if mk is not None:
        add("## 6. Market, descriptive upper bound (never used for selection)\n")
        add(f"Lines exist for {mk['n_games_with_lines']} of {mk['n_tune_games']} tune games; the market's capture time is unknown (likely closer to kickoff than the 90-minute model cutoff), so it is a context benchmark. "
            "Positive gain = the model's squared error is lower.\n")
        add(table([{"target": k, "n": v["n"], "RMSE model": v["rmse_model"], "RMSE market": v["rmse_market"], "MSE gain (model - market)": v["mse_gain_model_vs_market"], "CI low": v["ci_low"], "CI high": v["ci_high"]}
                   for k, v in mk.items() if isinstance(v, dict) and "rmse_model" in v], nd=3))
        if "win_probability" in mk:
            w = mk["win_probability"]
            add(f"Win probability log loss on {w['n']} games: model {_f(w['logloss_model'], 4)}, de-vigged market {_f(w['logloss_market_devigged'], 4)}.\n")

    pl = res["placebo"]
    add("## 7. Shuffled-outcome placebo\n")
    add(f"Each placebo permutes (home score, away score) pairs within season, seeded. Margin: B0 is refitted on the permuted labels ({pl['n']} permutations). Totals: the T1 winner and the best baseline are "
        f"REBUILT from the permuted history (ratings, baselines and outcomes all from permuted results; {pl['n_total']} permutations). Margin: a constant is optimal when nothing predicts the result, so B0's placebo gain is at or below zero and a real gain must clear it. "
        "Totals: the placebo null is NOT zero. On shuffled results a more heavily regularised head beats a less regularised one (a strongly shrunk T1 against a baseline that carries team deviations), "
        "so the real T1-against-baseline gain is to be read against the placebo distribution, and a real gain at or below the placebo's is explained by regularisation alone, never by team information. "
        "This is a SANITY AND LEAK CHECK, not a significance test: the T1 winner and the best baseline are held fixed (no re-selection over the 24 configurations inside a placebo), so the share of placebos at or above the real gain is not a p-value.\n")
    add(table([{"comparison": k, "real MSE gain": v["real_mse_gain"], "placebo mean": v["placebo_mean"], "placebo 95th pct": v["placebo_p95"], "placebo max": v["placebo_max"], "share of placebos >= real": v["share_placebo_ge_real"]}
               for k, v in pl.items() if isinstance(v, dict)], nd=4))

    add("## 8. Pre-declared definitions the owner may overrule before confirm is touched\n")
    add("All were committed (`config/phase3.toml`, `docs/PHASE3_PLAN.md`; the git history dates each) before any tune number existed, including the pre-scoring amendments listed in plan 7.1: the Gaussian is centred at mu plus the pool mean with pool covariance (ddof 1); "
        "win probability uses the integer-lattice continuity correction; energy score in unscaled points (Gaussian: 64000 antithetic whitened draws and the exact pair term); empirical joint region by Mahalanobis distance of pool pairs; "
        "baselines Bm0/Bt0/Bh0/Ba0 from 1999, Bt1 trailing three seasons, Bt2/Bh1/Ba1 shrink n/(n+8) with the 36-hour availability rule; T1 read out directly (no recalibration layer), max_seasons_back 4; "
        "total head = T1 only if its tune RMSE is below the best baseline's; placebo = within-season pair permutation.\n")
    add("## 9. Caveats stated plainly\n")
    for c in meta.get("caveats", []):
        add(f"- {c}")
    add("")
    add("## 10. What the owner decides at G3\n")
    add("Whether to open the confirm window (`g3_cleared = true`), after which each of the six K3 comparisons may be scored once. The T1 winner configuration is committed in `config/phase3.toml` before that.\n")
    add("**Design question for the owner (the rule was NOT changed by this study).** The pre-declared J3 gate asks that the dependence-preserving joint score be no worse, as a POINT ESTIMATE, than the "
        "independent-marginals comparator. If M and T are in truth independent, a correct joint model has an expected gain of zero, so the gate then fails about half the time by chance alone "
        "(a synthetic check with independent residuals gave a small negative gain with a confidence interval below zero and 0% of seasons improved). Options: keep the rule as written, "
        "adopt a stated non-inferiority margin, or make J3 report-only. The owner decides before confirm; this report only flags it.\n")
    return "\n".join(L)


def write_outputs(cfg: Config, res: dict, md: str, mk: dict | None, name: str = "s5") -> Path:
    out = cfg.paths.experiments / "phase3" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "tune_report.md").write_text(md)
    slim = {k: v for k, v in res.items() if k not in ("per_game", "residual_table", "authorisation")}
    dist = dict(slim["distribution"])
    dist.pop("per_game", None)
    dist.pop("base", None)
    dist["win_probability"] = {f: {k: v for k, v in w.items() if k not in ("p", "y", "non_tie", "game_id")} for f, w in dist["win_probability"].items()}
    slim["distribution"] = dist
    (out / "tune_results.json").write_text(json.dumps(P.json_ready({"results": slim, "market": mk}), indent=1, sort_keys=True))
    res["per_game"].drop(columns=[c for c in ("Bm0",) if False]).to_csv(out / "tune_per_game.csv.gz", index=False)
    return out


CAVEATS = [
    "The T1 configuration was selected on these same tune seasons (24 configurations), so every tune-window number involving T1 is optimistic by construction; confirm is the clean test.",
    "The warm-up residual pool (2003-2008) and, for later tune seasons, the pool seasons inside the tune window use T1 with hyper-parameters chosen on the tune window: a mild selection effect on the family comparison, to be re-checked on confirm.",
    "Totals are mostly noise: a model that beats the constant by a few hundredths of a point of RMSE is not a model with a demonstrable edge. The decision rests on confirm.",
    "The empirical family does not reproduce key-number clumping (plan 7.1 item 12); expect no advantage from that source.",
    "Coverage z-scores assume independent games (the plan's J1/J2 rule); games within a week share weather and officiating, so the true standard errors are somewhat larger.",
    "The market's capture time is unknown; it is shown as an upper-bound context benchmark and played no part in any choice.",
]


def run_and_write(cfg: Config, p2, p3, *, n_placebo: int | None = None, n_placebo_total: int | None = None, draws: int | None = None, n_boot: int | None = None,
                  out_name: str = "s5", inputs=None) -> dict:
    """Run the tune study end to end, write the G3 report and results, count the variants, and mark the window use completed."""
    import uuid

    from ..provenance import git_info
    from . import phase3_splits as S
    res = P.run_tune_study(cfg, p2, p3, n_placebo=n_placebo, n_placebo_total=n_placebo_total, draws=draws, n_boot=n_boot, inputs=inputs)
    tok = res["authorisation"]["tune_token"]
    inc = res["n_boot"]
    d = res["distribution"]
    mk = market_benchmark(cfg, tok, res["per_game"], d["win_probability"]["gaussian"], n_boot=inc, level=float(p3.raw["inference"]["ci_level"]))
    prior = P.total_variants(cfg)
    n_var = sum(res["variants_counted"].values())
    P.log_variants(cfg, {"kind": "phase3_tune_study", "stage": "s5_tune", "n_variants": n_var, "windows": ["tune"], "cumulative_before": prior,
                         "note": "8 baselines (Bm0 Bt0 Bt1 Bt2 Bh0 Ba0 Bh1 Ba1), 24 T1 configurations, 2 distribution families, scored on the tune window; B0 margin head is frozen and counted in Phase 2"})
    g = git_info(cfg.paths.root)
    meta = {"git_commit": g["commit"], "git_dirty": g["dirty"], "config_hash": p3.hash(), "variants_total": prior + n_var, "caveats": CAVEATS,
            "temperature_band": p3.raw["calibration"]["temperature_allowed_if_slope_outside"], "g3_cleared": p3.raw["gates"]["g3_cleared"]}
    md = render_tune_report(res, mk, meta)
    out = write_outputs(cfg, res, md, mk, out_name)
    run_id = uuid.uuid4().hex[:12]
    S.record_completed(cfg, p3, window="tune", comparison=None, run_id=run_id)
    res["market"], res["report_dir"], res["run_id"] = mk, out, run_id
    return res
