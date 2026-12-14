"""The exact product-measure comparator for J3 against brute force."""
import itertools

import numpy as np
import pytest

from nflpred.evaluation import independent as I


def brute_pair(a, b):
    return float(np.mean([np.hypot(a[i] - a[k], b[j] - b[l]) for i, k, j, l in itertools.product(range(len(a)), repeat=4)]))


def test_the_product_pair_term_is_exact_against_brute_force_when_unbinned():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 13, 14), rng.normal(0, 9, 14)
    assert I.product_pair_term(a, b, bins=10 ** 9) == pytest.approx(brute_pair(a, b), rel=1e-12)


def test_binning_error_is_far_below_the_decision_scale():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 13, 110), rng.normal(0, 13, 110)
    exact = I.product_pair_term(a, b, bins=10 ** 9)
    for bins in (3000, 800):
        assert abs(I.product_pair_term(a, b, bins=bins) / exact - 1) < 1e-4


def test_the_product_energy_score_is_the_exact_v_statistic_of_the_product_measure():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 13, 12), rng.normal(0, 9, 12)
    y = np.array([[3.0, -4.0], [10.0, 7.0]])
    got = I.product_energy_per_game(a, b, y[:, 0], y[:, 1], bins=10 ** 9)
    atoms = np.array(list(itertools.product(a, b)))
    for g in range(2):
        ex = np.mean(np.linalg.norm(atoms - y[g], axis=1))
        assert got[g] == pytest.approx(ex - 0.5 * brute_pair(a, b), rel=1e-12)


def test_for_independent_residuals_the_product_comparator_and_the_full_pool_agree_and_for_dependent_ones_the_pool_wins():
    from nflpred.evaluation.distribution import EnergyScorer
    from nflpred.models import joint as J
    rng = np.random.default_rng(3)
    for rho, want_gap in ((0.0, False), (0.6, True)):
        cov = np.array([[169.0, rho * 169.0], [rho * 169.0, 169.0]])
        pool = rng.multivariate_normal([0, 0], cov, size=500)
        fresh = rng.multivariate_normal([0, 0], cov, size=60)
        fam = J.EmpiricalFamily(J.ResidualPool(pool[:, 0], pool[:, 1]))
        full = EnergyScorer(fam, draws=1).per_game(np.zeros(60), np.zeros(60), fresh[:, 0], fresh[:, 1]).mean()
        prod = I.product_energy_per_game(pool[:, 0], pool[:, 1], fresh[:, 0], fresh[:, 1]).mean()
        gap = (prod - full) / full
        assert (gap > 0.01) if want_gap else (abs(gap) < 0.005), (rho, gap)
