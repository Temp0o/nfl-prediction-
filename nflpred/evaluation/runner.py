"""Run one evaluation end to end: authorise seasons -> walk forward -> metrics with CIs -> log it."""
from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..models.base import ModelSpec
from ..provenance import environment_info, git_info, sha256_bytes, utc_now_iso
from ..tracking import log_lockbox_access, new_run_id, write_record
from . import metrics as M
from .bootstrap import mean_ci
from .splits import ScoredSeasons, Splits
from .walkforward import walk_forward


@dataclass
class RunResult:
    record: dict
    predictions: pd.DataFrame
    record_path: Path | None = None


def prediction_hashes(pred: pd.DataFrame) -> dict:
    p = np.round(pred["p"].to_numpy(dtype="float64"), 6)
    return {"predictions_sha256_6dp": sha256_bytes(p.tobytes()),
            "game_ids_sha256": sha256_bytes("|".join(pred["game_id"].astype(str)).encode())}


def cluster_keys(pred: pd.DataFrame) -> np.ndarray:
    return (pred["season"].astype(str) + "-" + pred["week"].astype(str)).to_numpy()


def summarize(pred: pd.DataFrame, cfg: Config) -> dict:
    y, p = pred["y"].to_numpy(), pred["p"].to_numpy()
    groups = cluster_keys(pred)
    ev = cfg.evaluation
    per_game = {"accuracy": M.correct_per_game(y, p), "logloss": M.logloss_per_game(y, p),
                "brier": M.brier_per_game(y, p)}
    out = {"n": int(len(pred))}
    for k, v in per_game.items():
        out[k] = mean_ci(v, groups, n_boot=ev.bootstrap_n, level=ev.ci_level, seed=ev.seed)
    out["ece"] = M.expected_calibration_error(y, p, ev.ece_bins)
    out["reliability"] = M.reliability_table(y, p, ev.ece_bins)
    out["per_season"] = {str(s): {"n": int(len(g)), "accuracy": float(M.correct_per_game(g.y, g.p).mean()),
                                  "logloss": float(M.logloss_per_game(g.y, g.p).mean()),
                                  "brier": float(M.brier_per_game(g.y, g.p).mean())}
                         for s, g in pred.groupby("season")}
    out.update(prediction_hashes(pred))
    return out


def save_predictions(pred: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        pred.to_csv(f, index=False)


def load_predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def run_evaluation(df: pd.DataFrame, spec: ModelSpec, *, cfg: Config, scored: ScoredSeasons, window: str,
                   snapshot_id: str | None, snapshot_files: dict | None = None, log: bool = True,
                   kind: str = "model_eval") -> RunResult:
    pred = walk_forward(df, spec, scored)
    git = git_info(cfg.paths.root)
    run_id = new_run_id(spec.name, spec.spec_hash(), window)
    record = {
        "run_id": run_id, "kind": kind, "created_at": utc_now_iso(), "window": window,
        "purpose": scored.purpose, "reason": scored.reason, "seasons": list(scored.seasons),
        "model": spec.describe(), "model_hash": spec.spec_hash(),
        "independent_of_market": not spec.uses_market,
        "config_hash": cfg.hash(), "splits": cfg.raw["splits"],
        "snapshot": {"id": snapshot_id, "files": snapshot_files},
        "code": git, "environment": environment_info(),
        "metrics": summarize(pred, cfg),
    }
    if git["dirty"]:
        record["warning"] = "code tree was dirty: this run cannot be reproduced from its commit alone"
    record_path = None
    if log:
        record["predictions_file"] = f"{run_id}.csv.gz"
        save_predictions(pred, cfg.paths.runs / record["predictions_file"])
        record_path = write_record(record, cfg.paths.run_records)
        if scored.touches_lockbox:
            log_lockbox_access(cfg.paths.lockbox_log, {
                "ts": utc_now_iso(), "run_id": run_id, "purpose": scored.purpose, "reason": scored.reason,
                "lockbox_seasons": [s for s in scored.seasons if cfg.splits.lockbox[0] <= s <= cfg.splits.lockbox[1]],
                "pristine": False})
    return RunResult(record=record, predictions=pred, record_path=record_path)
