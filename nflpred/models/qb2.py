"""QB2: the candidate model adopted on 2026-12-30 by the rule fixed in docs/research/PREREG_ROUND4_2026-12-30.md.

B0's columns + F1 score-margin rating + F9 expected-quarterback value + the quarterback CHANGE the rating has not absorbed (`qb_change_diff`).
Two versions share the code:
  * as tested ("N1"):  carry-forward starter plus timed injury reports; no intercept refit. This is what every backtest figure refers to.
  * live ("QB2"):      also QB+'s depth-chart starter where a time-stamped chart exists (2025 on, so not testable on 2009-2015) and QB+'s recent-seasons
                       home-advantage intercept (no measurable effect on 2009-2015: +0.0000).
B0 stays the frozen baseline. QB2 writes nothing to the ledgers.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..features import pit
from ..features.qb_change import qb_change
from ..features.qb_chart import apply_override
from . import game_model as G
from .qb_plus import GROUPS, recency_intercept

NAME = "QB2"
VERSION = "1"
# What a reader sees. Every column belongs to exactly one factor, so the factors add up to the model's logit.
FACTORS = {"Team strength": ("elo_diff", "score_margin_edge"), "Quarterback": ("qb_exp_value_diff", "qb_change_diff"), "Rest": ("rest_diff",),
           "Setting": ("neutral_site", "is_playoff", "div_game", "indoor_prior")}


def spec() -> G.LadderSpec:
    return G.with_groups("score_ridge", "qb_expected_value", extra=("qb_change_diff",))


def build_frame(ctx: pit.BuildContext, depth_rows: pd.DataFrame | None) -> pd.DataFrame:
    """One row per target game. With `depth_rows`, the expected starter comes from the latest time-stamped depth chart where there is one."""
    if depth_rows is not None:
        apply_override(ctx, depth_rows)
    base = pit.build_frame(ctx, list(GROUPS)).df
    return base.merge(qb_change(ctx), left_on="game_id", right_index=True, how="left", validate="1:1")


@dataclass(frozen=True)
class Fitted:
    """A fitted model as plain numbers: median, mean, scale and coefficient per column (missing-value flags included), and the intercept."""
    target_season: int
    columns: tuple[str, ...]                 # model columns; a flag for a missing value is written "missing:<column>"
    median: dict
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coef: tuple[float, ...]
    intercept: float
    offset: float                            # the recent-seasons intercept refit (0 in the as-tested version)
    margin_mean: tuple[float, ...]           # the margin head on the same columns (no missing-value flags)
    margin_scale: tuple[float, ...]
    margin_coef: tuple[float, ...]
    margin_intercept: float
    margin_sd: float
    n_train: int
    train_seasons: tuple[int, int]

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.columns:
            if c.startswith("missing:"):
                cols.append(frame[c[8:]].isna().to_numpy(float))
            else:
                cols.append(frame[c].astype("float64").fillna(self.median[c]).to_numpy())
        return np.column_stack(cols)

    def contributions(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Each column's share of the logit, measured from an average game."""
        z = (self._design(frame) - np.array(self.mean)) / np.array(self.scale)
        return pd.DataFrame(z * np.array(self.coef), columns=list(self.columns), index=frame["game_id"].to_numpy())

    def logit(self, frame: pd.DataFrame) -> np.ndarray:
        return self.contributions(frame).sum(axis=1).to_numpy() + self.intercept + self.offset

    def predict(self, frame: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0 / (1.0 + np.exp(-self.logit(frame))), index=frame["game_id"].to_numpy(), name="p_home_win")

    def margin(self, frame: pd.DataFrame) -> pd.Series:
        """Expected home margin in points."""
        k = [i for i, c in enumerate(self.columns) if not c.startswith("missing:")]
        z = (self._design(frame)[:, k] - np.array(self.margin_mean)) / np.array(self.margin_scale)
        return pd.Series(z @ np.array(self.margin_coef) + self.margin_intercept, index=frame["game_id"].to_numpy(), name="margin_home")

    def factors(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The logit split into the reader's factors; "Home field" is what is left for an average game, so the row sums to the logit."""
        c = self.contributions(frame)
        name_of = {col: f for f, cols in FACTORS.items() for col in cols}
        out = c.T.groupby([name_of[x.removeprefix("missing:")] for x in c.columns]).sum().T.reindex(columns=list(FACTORS))
        out["Home field"] = self.intercept + self.offset
        return out

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def load(cls, path: Path) -> "Fitted":
        d = json.loads(Path(path).read_text())["model"]
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def fit(train: pd.DataFrame, target_season: int, *, offset: bool) -> Fitted:
    """`train` holds labelled games of seasons before `target_season` (home_win, margin, tie); ties are left out, as in every classifier here."""
    if int(train["season"].max()) >= target_season:
        raise ValueError("training rows must be from earlier seasons")
    t = train[train["margin"].notna() & (train["tie"] == 0)]
    f = list(spec().features)
    m = spec().classifier().build().fit(t[f], t["home_win"])
    imp, sc, lr = (s for _, s in m.steps)
    miss = [f"missing:{f[i]}" for i in imp.indicator_.features_] if imp.indicator_ is not None else []
    b = recency_intercept(m.decision_function(t[f]), t["home_win"], t["season"], target_season) if offset else 0.0
    h = G.margin_factory().fit(t[f], t["margin"])
    return Fitted(target_season=int(target_season), columns=tuple(f + miss), median={c: float(v) for c, v in zip(f, imp.statistics_)}, mean=tuple(map(float, sc.mean_)),
                  scale=tuple(map(float, sc.scale_)), coef=tuple(map(float, lr.coef_[0])), intercept=float(lr.intercept_[0]), offset=float(b),
                  margin_mean=tuple(map(float, h._sc.mean_)), margin_scale=tuple(map(float, h._sc.scale_)), margin_coef=tuple(map(float, h._m.coef_)),
                  margin_intercept=float(h._m.intercept_), margin_sd=float(h._sigma), n_train=int(len(t)), train_seasons=(int(t["season"].min()), int(t["season"].max())))
