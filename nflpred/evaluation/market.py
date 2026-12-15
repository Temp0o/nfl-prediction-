"""Evaluation-only betting-market reader (docs/PHASE3_PLAN.md section 7, last bullet).

The market is a BENCHMARK, never an input and never a selection criterion: its capture time is unknown (Phase 1: "benchmark data only until Phase 6"), so a
comparison with it is context, reported in its own column and paragraph next to (not instead of) the B0 comparison. This is the only module in Phase 3 that
reads the market table; `models/`, `features/` and `predictions/` may not (an architecture test enforces it). Seasons are restricted to an authorised scoring token,
so the reader cannot be used to look at a window nobody has authorised. It accepts only a Phase 3 token (`phase3_splits.authorize`): a Phase 0 or Phase 2 token is refused.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..data.schema import read_table, table_path
from ..data.settings import load_data_cfg
from ..data.tables.dims import MARKET_LINES
from .phase3_splits import require_phase3


def load_market(cfg: Config, scored, *, comparison: str | None = None, candidate: str | None = None) -> pd.DataFrame:
    """Market lines for the authorised seasons only: game_id, season, week, spread_line (home spread, positive = home favoured), total_line, moneylines.
    The caller names the comparison (and, on the validation window, the candidate) it is reading for; the token must have been issued for exactly that."""
    tok = require_phase3(scored, comparison=comparison, candidate=candidate)
    dcfg = load_data_cfg(cfg)
    df = read_table(table_path(dcfg.market_dir, MARKET_LINES), MARKET_LINES)
    return df[df["season"].isin(list(tok.seasons))].reset_index(drop=True)


def american_to_prob(ml) -> np.ndarray:
    """Implied probability (with the margin) of American odds."""
    ml = np.asarray(ml, dtype=float)
    ml = np.where((ml == 0) | ~np.isfinite(ml), np.nan, ml)                       # a missing or zero price is missing, not a probability
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ml < 0, -ml / (-ml + 100.0), 100.0 / (ml + 100.0))


def devig_home_win(home_ml, away_ml) -> np.ndarray:
    """The home win probability implied by the two moneylines after removing the margin proportionally; NaN when either price is missing."""
    h, a = american_to_prob(home_ml), american_to_prob(away_ml)
    return h / (h + a)


def market_forecasts(lines: pd.DataFrame) -> pd.DataFrame:
    """Per-game market point forecasts in the model's units: margin = spread_line (home favoured by that many), total = total_line, home points and away points
    implied by the two, and the de-vigged win probability."""
    out = pd.DataFrame({"game_id": lines["game_id"].to_numpy(), "season": lines["season"].to_numpy(), "week": lines["week"].to_numpy()})
    out["mu_m"] = lines["spread_line"].to_numpy(dtype=float)
    out["mu_t"] = lines["total_line"].to_numpy(dtype=float)
    out["mu_h"] = (out["mu_t"] + out["mu_m"]) / 2.0
    out["mu_a"] = (out["mu_t"] - out["mu_m"]) / 2.0
    out["p_home"] = devig_home_win(lines["home_moneyline"].to_numpy(dtype=float), lines["away_moneyline"].to_numpy(dtype=float))
    return out
