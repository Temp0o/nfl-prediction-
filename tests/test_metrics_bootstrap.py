import numpy as np
import pytest
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

from nflpred.evaluation import metrics as M
from nflpred.evaluation.bootstrap import bootstrap_means, mean_ci


@pytest.fixture
def yp():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.98, 500)
    return (rng.random(500) < p).astype(int), p


def test_metrics_match_scikit_learn(yp):
    y, p = yp
    assert M.logloss_per_game(y, p).mean() == pytest.approx(log_loss(y, np.clip(p, 1e-4, 1 - 1e-4)), abs=1e-12)
    assert M.brier_per_game(y, p).mean() == pytest.approx(brier_score_loss(y, p), abs=1e-12)
    assert M.correct_per_game(y, p).mean() == pytest.approx(accuracy_score(y, (p > 0.5).astype(int)))


def test_ece_perfect_vs_overconfident():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 40000)
    calibrated = (rng.random(40000) < p).astype(int)
    assert M.expected_calibration_error(calibrated, p) < 0.02
    always_home = np.ones(40000, dtype=int)
    assert M.expected_calibration_error(always_home, np.full(40000, 0.5)) == pytest.approx(0.5)


def test_regression_metrics():
    assert M.rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    assert M.mae([0, 0], [3, -4]) == pytest.approx(3.5)


def test_bootstrap_is_deterministic_and_seeded():
    v, g = np.random.default_rng(0).normal(size=300), np.repeat(np.arange(30), 10)
    a = mean_ci(v, g, n_boot=300, level=0.95, seed=1)
    assert a == mean_ci(v, g, n_boot=300, level=0.95, seed=1)
    assert a != mean_ci(v, g, n_boot=300, level=0.95, seed=2)
    assert a["ci_low"] < a["value"] < a["ci_high"]


def test_cluster_bootstrap_is_wider_than_naive_when_games_cluster():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(40), 15)
    v = rng.normal(size=40)[clusters] * 2 + rng.normal(size=600) * 0.2     # strong shared week effect
    wide = mean_ci(v, clusters, n_boot=1000, level=0.95, seed=0)
    naive = mean_ci(v, np.arange(600), n_boot=1000, level=0.95, seed=0)
    assert (wide["ci_high"] - wide["ci_low"]) > 2 * (naive["ci_high"] - naive["ci_low"])


def test_bootstrap_ci_has_roughly_nominal_coverage():
    rng, hits, trials = np.random.default_rng(5), 0, 200
    for t in range(trials):
        v = rng.normal(loc=1.0, size=200)
        ci = mean_ci(v, np.arange(200), n_boot=300, level=0.90, seed=t)
        hits += ci["ci_low"] <= 1.0 <= ci["ci_high"]
    assert 0.82 <= hits / trials <= 0.96


def test_bootstrap_means_shape():
    assert bootstrap_means(np.arange(10.0), np.repeat([0, 1], 5), 700, 0).shape == (700,)
