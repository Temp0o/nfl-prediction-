import numpy as np
import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.snapshot import SnapshotStore
from nflpred.evaluation import baseline_suite as bs


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture
def tmp_cfg(tmp_path):
    """Default settings, but every output path lives under tmp_path."""
    return load_config(root=tmp_path)


@pytest.fixture(scope="session")
def golden():
    return bs.load_golden()


@pytest.fixture(scope="session")
def store(cfg):
    return SnapshotStore(cfg.paths.store, cfg.paths.manifests)


@pytest.fixture(scope="session")
def v0_snapshot_id(store, golden):
    sid = golden["meta"]["snapshot_id"]
    if not store.exists(sid):
        pytest.skip(f"v0 snapshot {sid} not in local store; run: python -m nflpred snapshot restore-legacy")
    return sid


def make_games(first=2003, last=2026, per_season=80, seed=0) -> pd.DataFrame:
    """Synthetic games: home_win depends (noisily) on feature x. 20 weeks per season, 4 games a week."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(first, last + 1):
        for i in range(per_season):
            week = i // 4 + 1
            x = rng.normal()
            rows.append({"game_id": f"{s}_{i:03d}", "season": s, "week": week,
                         "gameday": pd.Timestamp(f"{s}-09-01") + pd.Timedelta(days=7 * (week - 1)),
                         "x": x, "tie": 0, "home_win": int(rng.random() < 1 / (1 + np.exp(-1.2 * x)))})
    return pd.DataFrame(rows)


@pytest.fixture
def games():
    return make_games()
