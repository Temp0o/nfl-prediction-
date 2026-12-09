import json

import pytest
from sklearn.linear_model import LogisticRegression

from nflpred.evaluation.baseline_suite import LEGACY_REASON
from nflpred.evaluation.compare import compare_runs
from nflpred.evaluation.runner import run_evaluation
from nflpred.evaluation.splits import Splits
from nflpred.models.base import ModelSpec
from nflpred.tracking import load_record, load_records, new_run_id, write_record


def spec(name="m", features=("x",), C=1.0):
    return ModelSpec(name, "t1", features, lambda: LogisticRegression(C=C))


def run(games, cfg, sp=None, window="w", purpose="dev", seasons=range(2012, 2018), reason=None, log=True):
    sc = Splits(cfg.splits).authorize(seasons, purpose, reason)
    return run_evaluation(games, sp or spec(), cfg=cfg, scored=sc, window=window, snapshot_id="snap-test",
                          snapshot_files={"f": "abc"}, log=log)


def test_record_contains_full_provenance_and_is_json(games, tmp_cfg):
    res = run(games, tmp_cfg)
    rec = json.loads(res.record_path.read_text())
    for key in ("run_id", "model", "model_hash", "config_hash", "snapshot", "code", "environment", "metrics",
                "purpose", "seasons", "independent_of_market"):
        assert key in rec
    assert rec["snapshot"] == {"id": "snap-test", "files": {"f": "abc"}}
    assert rec["independent_of_market"] is True
    m = rec["metrics"]
    assert m["accuracy"]["ci_low"] < m["accuracy"]["value"] < m["accuracy"]["ci_high"]
    assert set(m["per_season"]) == {str(s) for s in range(2012, 2018)}
    assert (tmp_cfg.paths.runs / rec["predictions_file"]).exists()


def test_same_inputs_give_identical_predictions_and_metrics(games, tmp_cfg):
    a, b = run(games, tmp_cfg, window="a"), run(games, tmp_cfg, window="b")
    for k in ("predictions_sha256_6dp", "game_ids_sha256", "n"):
        assert a.record["metrics"][k] == b.record["metrics"][k]
    assert a.record["metrics"]["logloss"] == b.record["metrics"]["logloss"]      # incl. seeded CI


def test_different_model_config_changes_hash_and_run_id(games, tmp_cfg):
    a, b = run(games, tmp_cfg, spec(C=1.0)), run(games, tmp_cfg, spec(C=0.1))
    assert a.record["model_hash"] != b.record["model_hash"]
    assert a.record["run_id"] != b.record["run_id"]


def test_market_use_is_recorded(games, tmp_cfg):
    g = games.assign(market_margin=games.x)
    res = run(g, tmp_cfg, spec("mk", ("x", "market_margin")))
    assert res.record["independent_of_market"] is False
    assert res.record["model"]["market_features"] == ["market_margin"]


def test_records_are_append_only(games, tmp_cfg):
    res = run(games, tmp_cfg)
    with pytest.raises(FileExistsError):
        write_record(res.record, tmp_cfg.paths.run_records)
    assert len(load_records(tmp_cfg.paths.run_records)) == 1
    assert load_record(res.record["run_id"], tmp_cfg.paths.run_records)["run_id"] == res.record["run_id"]


def test_no_log_writes_nothing(games, tmp_cfg):
    run(games, tmp_cfg, log=False)
    assert not tmp_cfg.paths.run_records.exists() and not tmp_cfg.paths.runs.exists()


def test_lockbox_contact_is_logged_permanently(games, tmp_cfg):
    run(games, tmp_cfg, purpose="legacy_reproduction", seasons=range(2022, 2027), reason=LEGACY_REASON)
    entries = [json.loads(l) for l in tmp_cfg.paths.lockbox_log.read_text().splitlines()]
    assert len(entries) == 1 and entries[0]["lockbox_seasons"] == [2024, 2025] and entries[0]["pristine"] is False
    run(games, tmp_cfg, purpose="dev", seasons=range(2012, 2015), window="x")
    assert len(tmp_cfg.paths.lockbox_log.read_text().splitlines()) == 1, "ordinary runs never touch the log"


def test_run_id_is_filesystem_safe():
    rid = new_run_id("v0_elo+qb_logreg", "abcdef1234567890", "official dev", now="2026-12-09T10:11:12Z")
    assert rid == "20261209T101112Z_v0_elo+qb_logreg-official-dev_abcdef12"


def test_compare_pools_runs_and_applies_promotion_rule(games, tmp_cfg):
    ref = [run(games, tmp_cfg, spec("ref", ("x",)), window="dev", seasons=range(2010, 2022)),
           run(games, tmp_cfg, spec("ref", ("x",)), window="val", purpose="validation", seasons=[2022, 2023])]
    cand = [run(games, tmp_cfg, spec("cand", ("x",), C=1.0), window="dev2", seasons=range(2010, 2022)),
            run(games, tmp_cfg, spec("cand", ("x",), C=1.0), window="val2", purpose="validation", seasons=[2022, 2023])]
    d = compare_runs([r.record["run_id"] for r in cand], [r.record["run_id"] for r in ref], tmp_cfg)
    assert d.n_games == sum(len(r.predictions) for r in ref)
    assert d.mean_diff == pytest.approx(0, abs=1e-12) and not d.promote     # identical model: nothing to promote
