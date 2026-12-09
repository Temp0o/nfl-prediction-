import subprocess

import numpy as np
import pytest

from nflpred.config import ConfigError, SplitsCfg, load_config
from nflpred.provenance import git_info, sha256_file, stable_hash


def test_default_config_loads_and_splits_are_contiguous(cfg):
    s = cfg.splits
    assert s.dev[1] + 1 == s.validation[0] and s.validation[1] + 1 == s.lockbox[0]
    assert s.lockbox[1] + 1 == s.live_start
    assert cfg.legacy.seasons("dev") == list(range(2010, 2020))


@pytest.mark.parametrize("kwargs", [
    dict(dev=(2009, 2021), validation=(2021, 2023), lockbox=(2024, 2025), live_start=2026),   # overlap
    dict(dev=(2009, 2021), validation=(2023, 2024), lockbox=(2025, 2025), live_start=2026),   # gap
    dict(dev=(2015, 2009), validation=(2016, 2017), lockbox=(2018, 2019), live_start=2020),   # reversed
    dict(dev=(1998, 2021), validation=(2022, 2023), lockbox=(2024, 2025), live_start=2026),   # no warm-up
])
def test_invalid_splits_rejected(kwargs):
    with pytest.raises(ConfigError):
        SplitsCfg(warmup_start=1999, **kwargs)


def test_config_hash_ignores_machine_paths(tmp_path):
    assert load_config().hash() == load_config(root=tmp_path).hash()


def test_stable_hash_is_order_independent_and_handles_numpy():
    assert stable_hash({"a": 1, "b": [1, 2]}) == stable_hash({"b": [1, 2], "a": 1})
    assert stable_hash({"a": np.float64(1.5), "n": np.int64(3)}) == stable_hash({"a": 1.5, "n": 3})
    assert stable_hash({"a": 1}) != stable_hash({"a": 2})


def test_sha256_file(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"abc")
    assert sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _git(cwd, *args):
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=cwd, check=True,
                   capture_output=True)


def test_git_dirty_flag_ignores_data_and_experiments(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "code.py").write_text("x = 1\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")
    assert git_info(tmp_path)["dirty"] is False
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "run.json").write_text("{}")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "big.csv").write_text("a")
    assert git_info(tmp_path)["dirty"] is False, "records and data must not make a run 'dirty'"
    (tmp_path / "code.py").write_text("x = 2\n")
    info = git_info(tmp_path)
    assert info["dirty"] is True and "code.py" in info["dirty_files"]
    assert len(info["commit"]) == 40


def test_git_info_outside_a_repo(tmp_path):
    assert git_info(tmp_path)["commit"] is None
