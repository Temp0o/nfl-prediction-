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
from ..features.ratings import (RatingSpec, margin_observations, offdef_observations, ratings_table, team_index)
from .multiplicity import analyze_family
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


FAMILIES = {   # family name -> (kind, recipe, tier, lambda grid key, instrument lookahead possible)
    "pass_epa": ("offdef", "pass_epa", "stats", "epa_pass", True),
    "rush_epa": ("offdef", "rush_epa", "stats", "epa_rush", True),
    "score_margin": ("margin", "margin", "score", "score_margin", False),
}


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
