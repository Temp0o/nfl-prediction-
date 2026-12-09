"""Requirement 7: any result can be reproduced from its recorded model version and data snapshot."""
import shutil

import pytest

from nflpred.data import legacy
from nflpred.data.snapshot import SnapshotStore
from nflpred.evaluation import baseline_suite as bs
from nflpred.evaluation.runner import run_evaluation
from nflpred.evaluation.splits import Splits


@pytest.mark.baseline
def test_record_can_be_replayed_from_its_snapshot_in_a_fresh_store(tmp_cfg, store, golden, v0_snapshot_id, tmp_path):
    df = bs.load_frame(store, v0_snapshot_id)
    spec = bs.specs_for(df)["v0_elo+qb_logreg"]
    sc = Splits(tmp_cfg.splits).authorize(range(2012, 2018), "legacy_reproduction", "repro test")
    first = run_evaluation(df, spec, cfg=tmp_cfg, scored=sc, window="w1", snapshot_id=v0_snapshot_id)

    # a "different machine": new empty store, snapshot rebuilt only from the manifest's files
    fresh = SnapshotStore(tmp_path / "other_store", tmp_cfg.paths.manifests)
    mat = store.materialize(v0_snapshot_id, tmp_path / "files")
    rebuilt = fresh.create({n: mat / n for n in store.load(v0_snapshot_id).files})
    assert rebuilt.id == v0_snapshot_id, "same bytes must give the same snapshot id"

    replay = run_evaluation(bs.load_frame(fresh, rebuilt.id), spec, cfg=tmp_cfg, scored=sc, window="w2",
                            snapshot_id=rebuilt.id)
    for k in ("predictions_sha256_6dp", "game_ids_sha256"):
        assert replay.record["metrics"][k] == first.record["metrics"][k]
    assert replay.record["model_hash"] == first.record["model_hash"]


@pytest.mark.baseline
def test_v0_inputs_are_recoverable_from_git_history(tmp_cfg, golden):
    """Data left git tracking in Phase 0; prove nothing was lost by rebuilding the snapshot from history."""
    import subprocess
    from nflpred.config import REPO_ROOT
    if subprocess.run(["git", "cat-file", "-e", f"{legacy.BASELINE_COMMIT}^{{commit}}"], cwd=REPO_ROOT,
                      capture_output=True).returncode != 0:
        pytest.skip(f"commit {legacy.BASELINE_COMMIT} not available (shallow clone?)")
    from nflpred.config import load_config
    real = load_config()
    fresh = SnapshotStore(tmp_cfg.paths.store, tmp_cfg.paths.manifests)
    snap = legacy.restore_from_git(real, fresh, golden["meta"]["snapshot_files"])
    assert snap.id == golden["meta"]["snapshot_id"]
    assert fresh.verify(snap.id) == []


def test_tampering_with_snapshot_data_blocks_a_run(tmp_path):
    import pandas as pd
    from nflpred.data.snapshot import SnapshotError
    s = SnapshotStore(tmp_path / "s", tmp_path / "m")
    f = tmp_path / "features.csv"
    f.write_text("a\n1\n")
    snap = s.create({"features.csv": f})
    s.path(snap.id, "features.csv").write_text("a\n999\n")
    with pytest.raises(SnapshotError):
        s.read_csv(snap.id, "features.csv")
