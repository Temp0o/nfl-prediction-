"""Compare runs on the games they share, and apply the promotion rule."""
from __future__ import annotations

import pandas as pd

from ..config import Config
from ..tracking import load_record
from . import metrics as M
from .promotion import PromotionDecision, decide
from .runner import cluster_keys, load_predictions


def _load(run_ids: list[str], cfg: Config) -> pd.DataFrame:
    frames = []
    for rid in run_ids:
        rec = load_record(rid, cfg.paths.run_records)
        frames.append(load_predictions(cfg.paths.runs / rec["predictions_file"]))
    return pd.concat(frames, ignore_index=True)


def compare_runs(candidate: list[str], reference: list[str], cfg: Config) -> PromotionDecision:
    """Pool each side's runs (e.g. a dev run + a validation run), then test candidate against reference."""
    a, b = _load(candidate, cfg), _load(reference, cfg)
    m = a.merge(b, on=["game_id", "season", "week", "y"], suffixes=("_c", "_r"))
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError(f"runs do not cover the same games (candidate {len(a)}, reference {len(b)}, shared {len(m)})")
    diff = M.logloss_per_game(m["y"], m["p_c"]) - M.logloss_per_game(m["y"], m["p_r"])
    return decide(diff, cluster_keys(m), m["season"].to_numpy(), cfg.promotion, cfg.evaluation)
