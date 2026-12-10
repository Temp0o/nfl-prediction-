"""Rating-level studies: tune and confirm rating hyper-parameters on how well the RATING ITSELF predicts margin.

The objective is walk-forward margin RMSE of a one-feature regression (margin ~ edge), never the win-probability
classifier. Tuning scores only the TUNE window (2009-2015); the CONFIRM window (2016-2021) is scored once per frozen
specification. Labels (margins) are attached here, after the features are built, from the labels module.
"""
from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pandas as pd

from ..config import Config
from ..data.pregame import PregameData
from ..data.settings import load_data_cfg
from ..features import labels, pit
from ..features.availability import PHASE1_RULE
from ..features.config import Phase2Cfg
from ..features.ratings import (FAMILIES, RatingSpec, frozen_specs, margin_observations, offdef_observations, ratings_table, team_index)
from .multiplicity import analyze_family, screening_table
from .phase2_splits import authorize_window
from .regression import GaussianLinear, RegressionSpec, cluster_keys, squared_error_per_game, summarize_regression, walk_forward_regression


def load_inputs(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    pg = PregameData(cfg, load_data_cfg(cfg))
    return pg.table("dim_game"), pg.table("team_game")


def grid_specs(p2: Phase2Cfg, family: str, recipe: str, tier: str, kind: str, lam_key: str, lookahead: bool) -> list[RatingSpec]:
    r = p2.raw["ratings"]
    return [RatingSpec(name=family, kind=kind, recipe=recipe, tier=tier, half_life_days=float(h), season_carry=float(c), lam=float(l),
                       max_seasons_back=int(r["max_seasons_back"]), instrument_lookahead_possible=lookahead)
            for h, c, l in itertools.product(r["half_life_days"], r["season_carry"], r["lambda"][lam_key])]


class Study:
    """Holds the shared context so every configuration is scored on identical games."""

    def __init__(self, cfg: Config, p2: Phase2Cfg, dim_game: pd.DataFrame, team_game: pd.DataFrame, cutoff: str = "final", last_season: int = 2021):
        self.cfg, self.p2, self.cutoff = cfg, p2, cutoff
        self.dim_game = dim_game
        self.ctx = pit.make_context(dim_game, cutoff, p2, cfg.asof, PHASE1_RULE, team_game=team_game)
        self.tidx = team_index(dim_game)
        t = self.ctx.targets
        keep = t["game_id"].isin(self.ctx.history["game_id"]) & (t["season"].astype("int64") <= last_season)
        self.targets = t[keep].reset_index(drop=True)
        self._obs: dict = {}

    def obs(self, spec: RatingSpec):
        key = (spec.kind, spec.recipe, spec.tier)
        if key not in self._obs:
            self._obs[key] = (margin_observations(self.ctx, self.tidx) if spec.kind == "margin"
                              else offdef_observations(self.ctx, spec.recipe, spec.tier, self.tidx))
        return self._obs[key]

    def table(self, spec: RatingSpec) -> pd.DataFrame:
        return ratings_table(self.obs(spec), spec, self.targets, self.tidx)

    def frame(self, extra: dict[str, pd.DataFrame]) -> pd.DataFrame:
        base = pd.DataFrame({"game_id": self.targets["game_id"].to_numpy(), "season": self.targets["season"].astype("int64").to_numpy(),
                             "week": self.targets["week"].astype("int64").to_numpy()})
        df = pd.concat([base] + [t.reset_index(drop=True) for t in extra.values()], axis=1)
        return labels.attach_labels(df, self.dim_game)

    def walk(self, df: pd.DataFrame, features: list[str], window: str, reason: str, name: str = "rating_level") -> pd.DataFrame:
        d = df.dropna(subset=features)
        scored = authorize_window(self.cfg, self.p2, window, reason)
        spec = RegressionSpec(name=name, version="1", features=tuple(features), factory=lambda: GaussianLinear(1.0), target="margin")
        return walk_forward_regression(d, spec, scored)


def rmse(pred: pd.DataFrame) -> float:
    return float(np.sqrt(squared_error_per_game(pred).mean()))


def tune_family(study: Study, specs: list[RatingSpec], *, window: str = "tune") -> pd.DataFrame:
    """Score every configuration of one family on the tune window. One row per configuration."""
    rows = []
    for spec in specs:
        df = study.frame({"r": study.table(spec)})
        pred = study.walk(df, [f"{spec.name}_edge"], window, f"rating-level tuning of {spec.name}")
        rows.append({"family": spec.name, "half_life_days": spec.half_life_days, "season_carry": spec.season_carry, "lam": spec.lam,
                     "rmse": rmse(pred), "n": len(pred), **{f"rmse_{s}": float(np.sqrt(np.mean((g.y - g.yhat) ** 2))) for s, g in pred.groupby("season")}})
    return pd.DataFrame(rows)


def pick_best(results: pd.DataFrame) -> pd.Series:
    """Lowest tune RMSE; ties within 1e-6 go to the larger penalty (simpler), then the longer half-life."""
    r = results.assign(_r=results["rmse"].round(6)).sort_values(["_r", "lam", "half_life_days"], ascending=[True, False, False])
    return r.iloc[0].drop("_r")


def grid_edges(results: pd.DataFrame, best: pd.Series) -> list[str]:
    """Axes on which the winner sits at the boundary of the pre-registered grid. The grid is NOT extended after the fact;
    this is reported so the reader knows the optimum may lie outside it."""
    out = []
    for col, label in (("half_life_days", "half-life"), ("season_carry", "season carry"), ("lam", "lambda")):
        vals = sorted(results[col].unique())
        if best[col] in (vals[0], vals[-1]):
            out.append(f"{label} ({'lowest' if best[col] == vals[0] else 'highest'} value in the grid)")
    return out


def baseline_elo_frame(study: Study) -> pd.DataFrame:
    from ..features.elo import elo_asof
    e = elo_asof(replace(study.ctx, targets=study.targets))
    return e.reset_index(drop=True)


def tune_all(cfg: Config, p2: Phase2Cfg, dim_game: pd.DataFrame, team_game: pd.DataFrame) -> dict:
    """The pre-registered grids, scored on the tune window only. Also scores the Elo-difference and constant baselines
    on the same games so the numbers have a reference."""
    study = Study(cfg, p2, dim_game, team_game, cutoff="final", last_season=p2.window("tune")[1])
    out: dict = {"families": {}, "n_configs": 0}
    for fam, (kind, recipe, tier, lam_key, la) in FAMILIES.items():
        specs = grid_specs(p2, fam, recipe, tier, kind, lam_key, la)
        res = tune_family(study, specs)
        out["families"][fam] = {"results": res, "best": pick_best(res)}
        out["n_configs"] += len(specs)
    e = baseline_elo_frame(study)
    df = study.frame({"e": e})
    out["baseline_elo_rmse"] = rmse(study.walk(df, ["elo_diff"], "tune", "rating-level Elo baseline"))
    pred = study.walk(df.assign(zero=0.0), ["zero"], "tune", "rating-level constant baseline")
    out["baseline_constant_rmse"] = rmse(pred)
    out["baseline_n"] = len(pred)
    return out


def render_tuning_markdown(res: dict, p2: Phase2Cfg) -> str:
    lines = ["# Rating hyper-parameter tuning (tune window 2009-2015, final cutoff)", "",
             "Objective: walk-forward margin RMSE of `margin ~ edge` (rating level; no classifier involved). "
             f"{res['n_configs']} configurations in total, pre-registered in config/phase2.toml.", "",
             f"Reference on the same {res['baseline_n']} games: Elo-difference margin model RMSE = {res['baseline_elo_rmse']:.4f}; "
             f"constant (home advantage only) = {res['baseline_constant_rmse']:.4f}.", ""]
    for fam, d in res["families"].items():
        r, b = d["results"], d["best"]
        lines += [f"## {fam}", "", f"Best: half-life {b['half_life_days']:.0f} d, season carry {b['season_carry']}, lambda {b['lam']:.0f} -> RMSE {b['rmse']:.4f}", "",
                  *( [f"Winner sits at the edge of the pre-registered grid on: {', '.join(edges)}. The grid was not extended after the fact.", ""]
                     if (edges := grid_edges(r, b)) else []),
                  "| half-life (d) | season carry | lambda | RMSE | " + " | ".join(c for c in r.columns if c.startswith("rmse_")) + " |",
                  "|---|---|---|---|" + "---|" * sum(c.startswith("rmse_") for c in r.columns)]
        for _, x in r.sort_values("rmse").iterrows():
            lines.append(f"| {x['half_life_days']:.0f} | {x['season_carry']} | {x['lam']:.0f} | {x['rmse']:.4f} | " +
                         " | ".join(f"{x[c]:.3f}" for c in r.columns if c.startswith("rmse_")) + " |")
        lines.append("")
    return "\n".join(lines)


def confirm_ratings(cfg: Config, p2: Phase2Cfg, dim_game: pd.DataFrame, team_game: pd.DataFrame) -> dict:
    """Frozen ratings vs Elo at the RATING level (margin RMSE of margin ~ one edge), scored on the confirm window
    (2016-2021, final cutoff) with simultaneous intervals over the three comparisons, plus the era-persistence table
    over tune + confirm seasons. No classifier is involved; nothing is tuned here."""
    inf = p2.inference
    specs = frozen_specs(p2)
    study = Study(cfg, p2, dim_game, team_game, cutoff="final", last_season=p2.window("confirm")[1])
    extra = {n: study.table(s) for n, s in specs.items()}
    extra["elo"] = baseline_elo_frame(study)
    df = study.frame(extra)
    feats = {"elo": "elo_diff", **{n: f"{n}_edge" for n in specs}}
    walks = {w: {m: study.walk(df, [f], w, f"frozen rating-level check ({m})", name=f"rating_{m}") for m, f in feats.items()}
             for w in ("tune", "confirm")}

    conf = walks["confirm"]
    ids = set.intersection(*(set(p["game_id"]) for p in conf.values()))
    conf = {m: p[p["game_id"].isin(ids)].sort_values("game_id").reset_index(drop=True) for m, p in conf.items()}
    base_se = squared_error_per_game(conf["elo"])
    diffs = {m: squared_error_per_game(conf[m]) - base_se for m in specs}
    groups, seasons = cluster_keys(conf["elo"]), conf["elo"]["season"].to_numpy()
    fam = analyze_family(diffs, groups, level=float(inf["ci_level"]), n_boot=int(inf["bootstrap_n"]), seed=0)
    screen = screening_table(fam, diffs, seasons, min_season_share=float(inf["min_season_consistency"]))
    summary = {m: summarize_regression(p, n_boot=int(inf["bootstrap_n"]), level=float(inf["ci_level"]), seed=0) for m, p in conf.items()}

    rows = []
    for w, pw in walks.items():
        common = set.intersection(*(set(p["game_id"]) for p in pw.values()))
        sub = {m: p[p["game_id"].isin(common)] for m, p in pw.items()}
        for s in sorted(sub["elo"]["season"].unique()):
            row = {"season": int(s), "window": w, "n": int((sub["elo"]["season"] == s).sum())}
            for m, p in sub.items():
                g = p[p["season"] == s]
                row[m] = float(np.sqrt(np.mean((g.y - g.yhat) ** 2)))
            rows.append(row)
    era = pd.DataFrame(rows)
    era["epa_minus_score_pass"] = era["pass_epa"] - era["score_margin"]
    era["epa_minus_score_rush"] = era["rush_epa"] - era["score_margin"]
    return {"specs": specs, "summary": summary, "family": fam, "screen": screen, "era": era, "n_games": len(ids),
            "config_hash": p2.hash()}


def render_confirm_markdown(res: dict) -> str:
    s, scr, era = res["summary"], res["screen"], res["era"]
    L = ["# Frozen ratings vs Elo at the rating level (confirm window 2016-2021, final cutoff)", "",
         f"Config hash {res['config_hash']}. Objective: walk-forward margin RMSE of `margin ~ edge`; one feature at a time; "
         f"{res['n_games']} games common to all four models. No classifier is involved and nothing was tuned on these seasons.", "",
         "Frozen specifications (chosen on 2009-2015 only):", ""]
    for n, sp in res["specs"].items():
        L.append(f"- `{n}`: half-life {sp.half_life_days:.0f} d, season carry {sp.season_carry}, lambda {sp.lam:.0f}"
                 + ("  [EPA instrument lookahead possible, see docs/EPA_MEASUREMENT.md]" if sp.instrument_lookahead_possible else ""))
    L += ["", "## RMSE by model", "", "| model | RMSE | 95% CI | bias |", "|---|---|---|---|"]
    for m, v in s.items():
        r = v["rmse"]
        L.append(f"| {m} | {r['value']:.3f} | [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {v['bias']:+.3f} |")
    L += ["", "## Paired difference in squared error vs Elo (negative = better than Elo)", "",
          "Simultaneous intervals cover all three comparisons at once; `naive` intervals are shown for contrast only. The `passes` "
          "column applies the tune-window screening rule (simultaneous upper bound < 0 and at least 70% of seasons better) for display. "
          "Keep decisions are taken in step 5 on the feature groups, with the confirm-window rule, not on this rating-level table.", "",
          "| model | mean diff | simultaneous 95% CI | naive 95% CI | Holm p | max-T p | seasons better than Elo | passes |",
          "|---|---|---|---|---|---|---|---|"]
    for m, x in scr.iterrows():
        L.append(f"| {m} | {x['diff']:+.2f} | [{x['ci_sim_low']:+.2f}, {x['ci_sim_high']:+.2f}] | [{x['ci_ind_low']:+.2f}, {x['ci_ind_high']:+.2f}] | "
                 f"{x['p_holm']:.3f} | {x['p_maxt']:.3f} | {x['season_share']:.0%} | {'yes' if x['pass'] else 'no'} |")
    L += ["", "## Era persistence: RMSE by season (tune seasons are in-sample for the hyper-parameters; confirm seasons are not)", "",
          "`pass-score` and `rush-score` are the RMSE of the EPA rating minus the RMSE of the score-based rating: positive = the "
          "score-based rating is better. A pattern of EPA doing better in later seasons than earlier ones would be consistent with the "
          "instrument-lookahead concern in docs/EPA_MEASUREMENT.md; a persistent gap in one direction would not.", "",
          "| season | window | n | Elo | score | pass EPA | rush EPA | pass-score | rush-score |", "|---|---|---|---|---|---|---|---|---|"]
    for _, x in era.iterrows():
        L.append(f"| {x['season']} | {x['window']} | {x['n']} | {x['elo']:.3f} | {x['score_margin']:.3f} | {x['pass_epa']:.3f} | {x['rush_epa']:.3f} | "
                 f"{x['epa_minus_score_pass']:+.3f} | {x['epa_minus_score_rush']:+.3f} |")
    for w in ("tune", "confirm"):
        e = era[era["window"] == w]
        L.append("")
        L.append(f"Mean {w} pass-score gap {e['epa_minus_score_pass'].mean():+.3f}, rush-score gap {e['epa_minus_score_rush'].mean():+.3f}.")
    return "\n".join(L) + "\n"
