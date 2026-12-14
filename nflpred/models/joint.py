"""The joint predictive distribution of a game's margin M = home - away and total T = home + away (docs/PHASE3_PLAN.md section 6).

The means come from the heads (B0's margin head, T1 or a baseline for the total); H = (T + M) / 2 and A = (T - M) / 2 hold for the means and for every draw by construction.
That establishes consistency of the MEANS only. The spread and the dependence come from a RESIDUAL POOL: the out-of-sample (M, T) residual pairs of earlier seasons. Two
families are built on the same pool and compared on equal terms (section 6.3):

  Gaussian   N(mu + pool mean, pool covariance), covariance with ddof = 1 (the pool's first moment is kept, so the comparison is not decided by a bias term)
  Empirical  the pool's residual PAIRS added to the means: dependence of any shape, linear or not, and the marginal shape (skew, tails) are preserved. The clumping of real
             margins on key numbers is NOT reproduced: residuals are taken around a continuous mean, which smooths the lattice (checked on synthetic data)

Independence of M and T is never assumed; it is a hypothesis the evaluation tests. Nothing here reads a file, a clock, a market column or a model: the module is plain
numpy and `math`, and it never sees which seasons a residual came from (the pool's out-of-sample construction is the evaluation layer's job and is tested there).

Conventions (declared in config/phase3.toml before any scoring):
  * Win probability uses an integer-lattice continuity correction, identical for both families: P(M* >= 0.5) + 0.5 * P(-0.5 <= M* < 0.5), M* = mu_M + r_M continuous.
    For the Gaussian this is exactly `game_model.margin_to_win_prob`.
  * Single-line probabilities are P(X* > line) on the continuous forecast, pushes ignored.
  * Probabilities of events involving BOTH M and T, joint regions, joint draws, and every interval, quantile, cdf or tail probability of H or A are withheld (`Withheld`)
    until the release gate of section 6.4 has passed: the caller must construct the distribution with `joint_released=True` (a real bool, read-only afterwards), which only
    the evaluation layer may do, to score the gate itself on the tune and confirm windows, or after the gate has been recorded as passed. Point forecasts of H and A
    (the means) are always available.
  * `Family` objects are the layer below the gate: serving and prediction code must go through `GamePredictiveDistribution` (tests/test_phase3_architecture.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Mapping

import numpy as np

# linear forms w . (M, T) of the four reported quantities
WEIGHTS: Mapping[str, tuple[float, float]] = {"margin": (1.0, 0.0), "total": (0.0, 1.0), "home": (0.5, 0.5), "away": (-0.5, 0.5)}
MIN_POOL = 30
MAX_QUADRATURE_RHO = 0.95                   # the 160-node quadrature of the joint tail is accurate to 1e-7 up to |rho| = 0.9 and degrades beyond (realistic rho is near 0)

_ERF = np.vectorize(math.erf, otypes=[float])
_N01 = NormalDist()


class JointError(ValueError):
    pass


def _Phi(z) -> np.ndarray:
    return 0.5 * (1.0 + _ERF(np.asarray(z, dtype=float) / math.sqrt(2.0)))


def _weights(which: str) -> np.ndarray:
    if which not in WEIGHTS:
        raise JointError(f"which must be one of {sorted(WEIGHTS)}, not {which!r}")
    return np.asarray(WEIGHTS[which], dtype=float)


# ------------------------------------------------------------------ identities
def means_from_points(home, away) -> tuple[np.ndarray, np.ndarray]:
    """(mu_M, mu_T) from expected home and away points."""
    h, a = np.asarray(home, dtype=float), np.asarray(away, dtype=float)
    return h - a, h + a


def points_from_means(mu_m, mu_t) -> tuple[np.ndarray, np.ndarray]:
    """(mu_H, mu_A) from the margin and total means: H = (T + M) / 2, A = (T - M) / 2, so H - A = M and H + A = T exactly (up to floating point)."""
    m, t = np.asarray(mu_m, dtype=float), np.asarray(mu_t, dtype=float)
    return (t + m) / 2.0, (t - m) / 2.0


# ------------------------------------------------------------------ the residual pool
@dataclass(frozen=True, eq=False)
class ResidualPool:
    """Out-of-sample residual pairs (r_M, r_T) = (M - mu_M, T - mu_T). Immutable, finite, at least MIN_POOL pairs."""
    r_m: np.ndarray
    r_t: np.ndarray

    def __post_init__(self):
        m, t = np.array(self.r_m, dtype=float).ravel(), np.array(self.r_t, dtype=float).ravel()
        if len(m) != len(t):
            raise JointError("the pool's margin and total residuals must be paired (equal length)")
        if len(m) < MIN_POOL:
            raise JointError(f"a residual pool needs at least {MIN_POOL} pairs, got {len(m)}")
        if not (np.isfinite(m).all() and np.isfinite(t).all()):
            raise JointError("the residual pool contains a non-finite value")
        m.setflags(write=False)
        t.setflags(write=False)
        object.__setattr__(self, "r_m", m)
        object.__setattr__(self, "r_t", t)

    @property
    def n(self) -> int:
        return len(self.r_m)

    @property
    def mean(self) -> np.ndarray:
        return np.array([self.r_m.mean(), self.r_t.mean()])

    @property
    def cov(self) -> np.ndarray:
        return np.cov(np.vstack([self.r_m, self.r_t]), ddof=1)

    def combo(self, which: str) -> np.ndarray:
        w = _weights(which)
        return w[0] * self.r_m + w[1] * self.r_t


# ------------------------------------------------------------------ families
class Family:
    """A residual distribution on (r_M, r_T). `cdf(which, z, strict)` is P(w.r <= z) (or < z when strict); `quantile` its inverse."""
    name = "family"

    def cdf(self, which: str, z, strict: bool = False) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def quantile(self, which: str, q: float) -> float:  # pragma: no cover - interface
        raise NotImplementedError

    def moments(self) -> dict:  # pragma: no cover - interface
        raise NotImplementedError

    def location(self) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def distance2(self, rm, rt) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def region_threshold2(self, level: float) -> float:  # pragma: no cover - interface
        raise NotImplementedError

    def draw(self, k: int, rng: np.random.Generator) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def p_both_over(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


def _mahalanobis2(rm, rt, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    d = np.stack([np.asarray(rm, dtype=float) - mean[0], np.asarray(rt, dtype=float) - mean[1]], axis=-1)
    inv = np.linalg.inv(cov)
    return np.einsum("...i,ij,...j->...", d, inv, d)


class GaussianFamily(Family):
    """Bivariate Gaussian residual: mean and covariance of the pool (ddof = 1)."""
    name = "gaussian"

    def __init__(self, mean, cov):
        self.mean = np.asarray(mean, dtype=float).copy()
        self.cov = np.asarray(cov, dtype=float).copy()
        if self.mean.shape != (2,) or self.cov.shape != (2, 2) or not (np.isfinite(self.mean).all() and np.isfinite(self.cov).all()):
            raise JointError("a Gaussian family needs a finite mean (2,) and covariance (2, 2)")
        if not np.allclose(self.cov, self.cov.T, atol=1e-12) or np.linalg.eigvalsh(self.cov).min() <= 0:
            raise JointError("the covariance must be symmetric positive definite")

    @classmethod
    def from_pool(cls, pool: ResidualPool) -> "GaussianFamily":
        return cls(pool.mean, pool.cov)

    def _ms(self, which: str) -> tuple[float, float]:
        w = _weights(which)
        return float(w @ self.mean), float(math.sqrt(w @ self.cov @ w))

    def cdf(self, which, z, strict=False):
        m, s = self._ms(which)
        z = np.asarray(z, dtype=float)
        if np.isnan(z).any():
            raise JointError("cdf of a NaN")
        return _Phi((z - m) / s)                                       # continuous: strict and non-strict coincide

    def quantile(self, which, q):
        if not 0.0 < q < 1.0:
            raise JointError("q must lie strictly between 0 and 1")
        m, s = self._ms(which)
        return m + s * _N01.inv_cdf(q)

    def moments(self):
        return _moments(self.cov)

    def location(self):
        return self.mean

    def distance2(self, rm, rt):
        return _mahalanobis2(rm, rt, self.mean, self.cov)

    def region_threshold2(self, level):
        if not 0.0 < level < 1.0:
            raise JointError("level must lie strictly between 0 and 1")
        return -2.0 * math.log(1.0 - level)                            # chi-square quantile with two degrees of freedom

    def draw(self, k, rng):
        L = np.linalg.cholesky(self.cov)
        return self.mean + rng.standard_normal((k, 2)) @ L.T

    def p_both_over(self, a, b):
        """P(r_M > a and r_T > b) for each (a, b), by Gauss-Legendre quadrature over r_M of the conditional tail of r_T (deterministic)."""
        a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
        sm, st = math.sqrt(self.cov[0, 0]), math.sqrt(self.cov[1, 1])
        rho = self.cov[0, 1] / (sm * st)
        if abs(rho) > MAX_QUADRATURE_RHO:
            raise JointError(f"the pool correlation {rho:.3f} is beyond +-{MAX_QUADRATURE_RHO}: the quadrature of the joint tail is not accurate there")
        cond_sd = st * math.sqrt(1.0 - rho * rho)
        x, w = np.polynomial.legendre.leggauss(160)
        out = np.empty(a.shape, dtype=float)
        for idx in np.ndindex(a.shape):
            lo = max((a[idx] - self.mean[0]) / sm, -9.0)                # below -9 sd the mass is 1e-19: an infinite bound is the same as -9
            hi = max(lo, 0.0) + 9.0
            if lo >= hi:
                out[idx] = 0.0
                continue
            u = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)                  # standardised r_M on (lo, hi); beyond 9 sd the mass is below 1e-18
            dens = np.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
            cmean = self.mean[1] + rho * st * u
            tail = 1.0 - _Phi((b[idx] - cmean) / cond_sd)
            out[idx] = float(0.5 * (hi - lo) * np.sum(w * dens * tail))
        return out


class EmpiricalFamily(Family):
    """The pool's residual pairs are the distribution: any dependence, and the clumping of real margins, is preserved."""
    name = "empirical"

    def __init__(self, pool: ResidualPool):
        self.pool = pool
        self._sorted = {k: np.sort(pool.combo(k)) for k in WEIGHTS}
        self._mean, self._cov = pool.mean, pool.cov
        if not np.isfinite(self._cov).all() or np.linalg.eigvalsh(self._cov).min() <= 1e-12 * max(float(np.trace(self._cov)), 1e-300):
            raise JointError("the empirical pool's covariance is singular or degenerate: the residuals are collinear or constant")
        self._d2 = None

    @classmethod
    def from_pool(cls, pool: ResidualPool) -> "EmpiricalFamily":
        return cls(pool)

    def cdf(self, which, z, strict=False):
        _weights(which)
        z = np.asarray(z, dtype=float)
        if np.isnan(z).any():
            raise JointError("cdf of a NaN")
        s = self._sorted[which]
        return np.searchsorted(s, z, side="left" if strict else "right") / len(s)

    def quantile(self, which, q):
        if not 0.0 < q < 1.0:
            raise JointError("q must lie strictly between 0 and 1")
        _weights(which)
        return float(np.quantile(self._sorted[which], q, method="linear"))

    def moments(self):
        return _moments(self._cov)

    def location(self):
        return self._mean

    def distance2(self, rm, rt):
        return _mahalanobis2(rm, rt, self._mean, self._cov)

    def region_threshold2(self, level):
        if not 0.0 < level < 1.0:
            raise JointError("level must lie strictly between 0 and 1")
        if self._d2 is None:
            self._d2 = np.sort(self.distance2(self.pool.r_m, self.pool.r_t))
        return float(np.quantile(self._d2, level, method="linear"))

    def draw(self, k, rng):
        i = rng.integers(0, self.pool.n, size=k)
        return np.stack([self.pool.r_m[i], self.pool.r_t[i]], axis=-1)

    def p_both_over(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
        return np.array([np.mean((self.pool.r_m > ai) & (self.pool.r_t > bi)) for ai, bi in zip(a.ravel(), b.ravel())]).reshape(a.shape)


def _moments(cov: np.ndarray) -> dict:
    vm, vt, c = float(cov[0, 0]), float(cov[1, 1]), float(cov[0, 1])
    return {"var_margin": vm, "var_total": vt, "cov_margin_total": c, "corr_margin_total": c / math.sqrt(vm * vt),
            "var_home": (vm + vt + 2.0 * c) / 4.0, "var_away": (vm + vt - 2.0 * c) / 4.0, "cov_home_away": (vt - vm) / 4.0}


def make_family(name: str, pool: ResidualPool) -> Family:
    if name == "gaussian":
        return GaussianFamily.from_pool(pool)
    if name == "empirical":
        return EmpiricalFamily.from_pool(pool)
    raise JointError(f"unknown family {name!r}; expected 'gaussian' or 'empirical'")


# ------------------------------------------------------------------ the predictive distribution
@dataclass(frozen=True)
class Withheld:
    """Returned in place of an output that has not passed its release gate (docs section 6.4). Never a number, and never silently truthy."""
    reason: str

    def __bool__(self):
        raise TypeError("a Withheld output has no truth value: check `isinstance(x, Withheld)` before using it")


HA_WITHHELD = ("withheld: intervals, quantiles and tail probabilities of the home or away score are released only after the gates J1-J4 have passed on the tune and "
               "confirm windows (docs/PHASE3_PLAN.md section 6.4); the point forecasts of H and A are available")
JOINT_WITHHELD = ("withheld: probabilities of events involving both the margin and the total, and joint regions, are released only after the joint gates J1-J4 "
                  "have passed on the tune and confirm windows (docs/PHASE3_PLAN.md section 6.4)")


class GamePredictiveDistribution:
    """Predictive distribution for one or many games: the means (mu_M, mu_T) per game and one residual family shared by all of them.

    All methods are vectorised over games and return numpy arrays (length = number of games). `which` is one of margin, total, home, away."""

    def __init__(self, mu_m, mu_t, family: Family, *, joint_released: bool = False):
        self.mu_m = np.atleast_1d(np.asarray(mu_m, dtype=float)).copy()
        self.mu_t = np.atleast_1d(np.asarray(mu_t, dtype=float)).copy()
        if self.mu_m.shape != self.mu_t.shape or self.mu_m.ndim != 1:
            raise JointError("mu_m and mu_t must be one-dimensional and of equal length")
        if not (np.isfinite(self.mu_m).all() and np.isfinite(self.mu_t).all()):
            raise JointError("a mean is not finite")
        if joint_released is not True and joint_released is not False:
            raise JointError(f"joint_released must be the bool True or False, not {joint_released!r}")
        self.family = family
        object.__setattr__(self, "_joint_released", joint_released)

    @property
    def joint_released(self) -> bool:
        return self._joint_released

    def __setattr__(self, name, value):
        if name in ("joint_released", "_joint_released", "family", "mu_m", "mu_t") and "_joint_released" in self.__dict__:
            raise AttributeError(f"{name} is read-only once a distribution is built")
        object.__setattr__(self, name, value)

    @property
    def n(self) -> int:
        return len(self.mu_m)

    # ---- means and the identities
    def center(self, which: str) -> np.ndarray:
        """w . mu : the forecast mean (before the family's location shift)."""
        w = _weights(which)
        return w[0] * self.mu_m + w[1] * self.mu_t

    def mean(self, which: str) -> np.ndarray:
        """Predictive mean of the quantity: the head's mean plus the family's location shift (the pool's mean residual; 0 on average for an unbiased head)."""
        w = _weights(which)
        return self.center(which) + float(w @ np.asarray(self.family.location(), dtype=float))

    def implied(self) -> dict:
        """Variances and covariances of M, T, H, A implied by the family (Gaussian Sigma; the pool's sample covariance for the empirical family)."""
        return self.family.moments()

    # ---- marginals
    def _gated(self, which: str) -> bool:
        """H and A distributions are withheld before the release gate (the margin and total marginals are not: they need only their own calibration)."""
        _weights(which)
        return which in ("home", "away") and not self._joint_released

    def cdf(self, which: str, x, strict: bool = False):
        if self._gated(which):
            return Withheld(HA_WITHHELD)
        return self.family.cdf(which, np.asarray(x, dtype=float) - self.center(which), strict)

    def quantile(self, which: str, q: float):
        if self._gated(which):
            return Withheld(HA_WITHHELD)
        return self.center(which) + self.family.quantile(which, q)

    def interval(self, which: str, level: float):
        if not 0.0 < level < 1.0:
            raise JointError("level must lie strictly between 0 and 1")
        if self._gated(which):
            return Withheld(HA_WITHHELD)
        return self.quantile(which, 0.5 - level / 2.0), self.quantile(which, 0.5 + level / 2.0)

    def p_home_win(self) -> np.ndarray:
        """P(M* >= 0.5) + 0.5 P(-0.5 <= M* < 0.5) = 1 - 0.5 (P(M* < 0.5) + P(M* < -0.5))."""
        return 1.0 - 0.5 * (self.cdf("margin", 0.5, strict=True) + self.cdf("margin", -0.5, strict=True))

    def p_over(self, which: str, line):
        """P(X* > line) on the continuous forecast, pushes ignored (not renormalised). With a home spread s (positive = the home team is favoured, the market table's
        convention) the home team covers when M > s, so a cover is p_over('margin', s); an over is p_over('total', the posted total). `Withheld` for H and A before the gate."""
        c = self.cdf(which, line)
        return c if isinstance(c, Withheld) else 1.0 - c

    # ---- outputs that involve both M and T: withheld until the gate has passed
    def p_both_over(self, margin_value, total_value):
        """P(M* > margin_value and T* > total_value), or `Withheld` before the joint release gate."""
        if not self._joint_released:
            return Withheld(JOINT_WITHHELD)
        a = np.asarray(margin_value, dtype=float) - self.mu_m
        b = np.asarray(total_value, dtype=float) - self.mu_t
        if np.isnan(a).any() or np.isnan(b).any():
            raise JointError("p_both_over of a NaN")
        return self.family.p_both_over(a, b)

    def region_contains(self, level: float, m_obs, t_obs):
        """Is the observed (M, T) inside the central joint region of nominal `level`? (Mahalanobis region for the Gaussian family; the pool's distance-quantile region
        for the empirical family.) `Withheld` before the joint release gate; the evaluation layer builds a released distribution to score J2 on tune and confirm."""
        if not self._joint_released:
            return Withheld(JOINT_WITHHELD)
        rm, rt = np.asarray(m_obs, dtype=float) - self.mu_m, np.asarray(t_obs, dtype=float) - self.mu_t
        if not (np.isfinite(rm).all() and np.isfinite(rt).all()):
            raise JointError("region_contains of a non-finite observation")
        d2 = self.family.distance2(rm, rt)
        return d2 <= self.family.region_threshold2(level)

    # ---- sampling (tests, simulation checks): joint draws allow joint probabilities, so they are behind the same gate
    def draw(self, k: int, rng: np.random.Generator):
        """k joint draws per game, shape (k, n_games, 2) holding (M*, T*); `Withheld` before the joint release gate."""
        if not self._joint_released:
            return Withheld(JOINT_WITHHELD)
        r = self.family.draw(k * self.n, rng).reshape(k, self.n, 2)
        return r + np.stack([self.mu_m, self.mu_t], axis=-1)[None, :, :]

    def at(self, i: int) -> "GamePredictiveDistribution":
        return GamePredictiveDistribution(self.mu_m[i], self.mu_t[i], self.family, joint_released=self._joint_released)


def build(mu_m, mu_t, pool: ResidualPool, family: str, *, joint_released: bool = False) -> GamePredictiveDistribution:
    return GamePredictiveDistribution(mu_m, mu_t, make_family(family, pool), joint_released=joint_released)
