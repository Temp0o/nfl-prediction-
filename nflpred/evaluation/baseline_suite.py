"""The permanent v0 baseline: benchmark suite, logged runs, and verification against frozen golden numbers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..data.snapshot import SnapshotStore
from ..models import baseline_v0 as v0
from ..provenance import git_info, environment_info, utc_now_iso
from ..tracking import new_run_id, write_record
from . import metrics as M
from .bootstrap import mean_ci
from .runner import RunResult, cluster_keys, prediction_hashes, run_evaluation
from .splits import ScoredSeasons, Splits
from .walkforward import no_ties, walk_forward

GOLDEN_PATH = Path(__file__).resolve().parents[2] / "tests" / "golden" / "baseline_v0.json"
LEGACY_REASON = ("Reproduce the frozen v0 results. v0 was evaluated on these seasons before the lockbox was "
                 "defined, so any lockbox seasons in this window were already exposed.")
KEY_MODELS = ["base_rate", "v0_elo_logreg", v0.INDEPENDENT, v0.MARKET_ONLY, v0.MARKET_AWARE]

RULES = {
    "always_home": lambda d: np.ones(len(d)),
    "elo_sign": lambda d: (d["elo_diff"] > 0).astype(float).to_numpy(),
    "vegas_pick": lambda d: (d["spread_line"] >= 0).astype(float).to_numpy(),
}


def load_golden(path: Path = GOLDEN_PATH) -> dict:
    return json.loads(Path(path).read_text())


def load_frame(store: SnapshotStore, snapshot_id: str) -> pd.DataFrame:
    return store.read_csv(snapshot_id, "features.csv", parse_dates=["gameday"])


def windows(cfg: Config) -> list[tuple[str, str, list[int], str | None]]:
    sp = Splits(cfg.splits)
    return [("official_dev", "dev", sp.seasons("dev"), None),
            ("official_validation", "validation", sp.seasons("validation"), None),
            ("legacy_dev", "legacy_reproduction", cfg.legacy.seasons("dev"), LEGACY_REASON),
            ("legacy_holdout", "legacy_reproduction", cfg.legacy.seasons("holdout"), LEGACY_REASON)]


def specs_for(df: pd.DataFrame) -> dict:
    allspecs = v0.all_specs(df.columns)
    allspecs["base_rate"] = v0.base_rate_spec()
    return allspecs


def rule_baselines(df: pd.DataFrame, scored: ScoredSeasons, cfg: Config) -> dict:
    d = df[no_ties(df) & df["season"].isin(scored.seasons)]
    groups = cluster_keys(d)
    ev = cfg.evaluation
    out = {}
    for name, rule in RULES.items():
        correct = (rule(d) == d["home_win"].to_numpy()).astype(float)
        out[name] = {"n": int(len(d)), "accuracy": mean_ci(correct, groups, n_boot=ev.bootstrap_n,
                                                            level=ev.ci_level, seed=ev.seed)}
    return out


def run_baseline_suite(cfg: Config, store: SnapshotStore, snapshot_id: str, log: bool = True) -> list[RunResult]:
    df = load_frame(store, snapshot_id)
    snap = store.load(snapshot_id)
    files = {n: e["sha256"] for n, e in snap.files.items()}
    specs = specs_for(df)
    splits = Splits(cfg.splits)
    results = []
    for window, purpose, seasons, reason in windows(cfg):
        scored = splits.authorize(seasons, purpose, reason)
        for name in KEY_MODELS:
            results.append(run_evaluation(df, specs[name], cfg=cfg, scored=scored, window=window,
                                          snapshot_id=snapshot_id, snapshot_files=files, log=log))
        rb = rule_baselines(df, scored, cfg)
        record = {"run_id": new_run_id("rule_baselines", "none", window), "kind": "rule_baselines",
                  "created_at": utc_now_iso(), "window": window, "purpose": purpose, "reason": reason,
                  "seasons": list(scored.seasons), "snapshot": {"id": snapshot_id, "files": files},
                  "config_hash": cfg.hash(), "code": git_info(cfg.paths.root),
                  "environment": environment_info(), "rules": rb}
        if log:
            write_record(record, cfg.paths.run_records)
        results.append(RunResult(record=record, predictions=pd.DataFrame()))
    return results


def verify_against_golden(cfg: Config, store: SnapshotStore, golden: dict, snapshot_id: str | None = None,
                          keys: list[str] | None = None, tol: float = 1e-9) -> list[dict]:
    """Re-run v0 through the new engine and compare with the numbers frozen from the original code."""
    snapshot_id = snapshot_id or golden["meta"]["snapshot_id"]
    df = load_frame(store, snapshot_id)
    specs = specs_for(df)
    splits = Splits(cfg.splits)
    report = []
    for window, seasons in (("legacy_dev", cfg.legacy.seasons("dev")), ("legacy_holdout", cfg.legacy.seasons("holdout"))):
        scored = splits.authorize(seasons, "legacy_reproduction", LEGACY_REASON)
        for key, want in golden["models"].items():
            w, fs, est = key.split("|")
            if w != window:
                continue
            name = f"v0_{fs}_{est}"
            if keys is not None and name not in keys:
                continue
            pred = walk_forward(df, specs[name], scored)
            y, p = pred["y"], pred["p"]
            got = {"n": len(pred), "acc": float(M.correct_per_game(y, p).mean()),
                   "logloss": float(M.logloss_per_game(y, p).mean()), "brier": float(M.brier_per_game(y, p).mean()),
                   **prediction_hashes(pred)}
            diffs = {k: abs(got[k] - want[k]) for k in ("acc", "logloss", "brier")}
            report.append({"window": window, "model": name, "n_match": got["n"] == want["n"],
                           "metrics_match": all(d <= tol for d in diffs.values()), "max_abs_diff": max(diffs.values()),
                           "game_ids_match": got["game_ids_sha256"] == want["game_id_sha256"],
                           "bitwise_predictions_match": got["predictions_sha256_6dp"] == want["pred_sha256_6dp"],
                           "got": got, "want": want})
    return report
