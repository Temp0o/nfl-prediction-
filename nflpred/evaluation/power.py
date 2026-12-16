"""Power and accrual arithmetic for the F1 shadow evaluation (docs/PHASE3_PLAN.md section 8). Planning numbers only; nothing here scores a game.

The shadow test compares per-game log loss of B0 + F1 with B0 on games both predicted officially. The planning model is the one the plan states:
independent paired differences with standard deviation `sd`, a one-sided test at `alpha`, and a true mean difference `delta` (negative = F1 better).
`PLANNING_SD` is backed out of the committed tune-window screening table (experiments/phase2/screening.md, F1_score_ridge): the naive 95% interval
[-0.0050, -0.0007] on n = 1,866 games gives a standard error of 0.0043 / (2 x 1.96) = 0.0011 and a per-game sd of 0.0011 x sqrt(1,866) = 0.0474.
That standard error comes from a week-clustered bootstrap, so the sd already carries the clustering. Rounding of the published endpoints moves it by about +-1%.
"""
from __future__ import annotations

import math
from statistics import NormalDist

_N = NormalDist()

PLANNING_SD = 0.0474                 # per-game sd of the paired log-loss difference, from the tune-window screening table
TUNE_EFFECT = -0.0028                # F1's tune-window estimate (a winner's curse probably overstates it)
TUNE_N = 1866
REGULAR_SEASON_GAMES = 272           # 17-game schedule, 32 teams
PLAYOFF_GAMES = 13                   # 6 wild card + 4 divisional + 2 conference + 1 Super Bowl
REGULAR_SEASON_WEEKS = 18


def _prob(name: str, v: float) -> None:
    if not 0 < v < 1:
        raise ValueError(f"{name} must be in (0, 1), not {v!r}")


def implied_sd(ci_low: float, ci_high: float, n: int, level: float = 0.95) -> float:
    """Per-game sd implied by a symmetric interval on a mean of n games."""
    _prob("level", level)
    if n < 1:
        raise ValueError(f"n must be at least 1, not {n!r}")
    if not ci_low < ci_high:
        raise ValueError(f"interval bounds must be ordered (ci_low < ci_high), got [{ci_low}, {ci_high}]")
    z = _N.inv_cdf(0.5 + level / 2)
    return (ci_high - ci_low) / (2 * z) * math.sqrt(n)


def power(n: float, delta: float, sd: float = PLANNING_SD, alpha: float = 0.05) -> float:
    """One-sided power to detect a mean difference of `delta` (sign ignored) with n paired games."""
    _prob("alpha", alpha)
    if not sd > 0:
        raise ValueError(f"sd must be positive, not {sd!r}")
    if n <= 0:
        return 0.0
    return _N.cdf(abs(delta) * math.sqrt(n) / sd - _N.inv_cdf(1 - alpha))


def n_for_power(delta: float, sd: float = PLANNING_SD, target: float = 0.80, alpha: float = 0.05) -> float:
    """Games needed for `target` power. Scales with 1 / delta^2: half the effect needs four times the games."""
    _prob("alpha", alpha)
    _prob("target", target)
    if not sd > 0:
        raise ValueError(f"sd must be positive, not {sd!r}")
    if delta == 0:
        raise ValueError("delta must be non-zero: no number of games detects a zero effect")
    return ((_N.inv_cdf(1 - alpha) + _N.inv_cdf(target)) * sd / abs(delta)) ** 2


def accrual(remaining_2026_regular: int, coverage: float = 1.0, *, first_full_season: int = 2027, through: int = 2040,
            per_regular: int = REGULAR_SEASON_GAMES, per_playoff: int = PLAYOFF_GAMES) -> list[dict]:
    """Cumulative number of OFFICIAL shadow-paired games after each stage, if a fraction `coverage` of all remaining games gets an official entry
    for both models. Stages: end of the 2026 regular season, end of 2026 playoffs, then regular season and playoffs of each later season."""
    if not 0 <= coverage <= 1:
        raise ValueError(f"coverage must be in [0, 1], not {coverage!r}")
    rows, cum = [], 0.0
    cum += remaining_2026_regular * coverage
    rows.append({"stage": "2026 regular season ends", "cumulative": cum})
    cum += per_playoff * coverage
    rows.append({"stage": "2026 playoffs end", "cumulative": cum})
    for s in range(first_full_season, through + 1):
        cum += per_regular * coverage
        rows.append({"stage": f"{s} regular season ends", "cumulative": cum})
        cum += per_playoff * coverage
        rows.append({"stage": f"{s} playoffs end", "cumulative": cum})
    return rows


def crossing(target: int, remaining_2026_regular: int, coverage: float = 1.0, **kw) -> dict:
    """First stage at which the cumulative count reaches `target`, with the season and an approximate regular-season week when it falls inside one."""
    rows = accrual(remaining_2026_regular, coverage, **kw)
    prev = 0.0
    for r in rows:
        if r["cumulative"] >= target:
            kind = "regular" if "regular" in r["stage"] else "playoffs"
            season = int(r["stage"][:4])
            if kind == "regular":
                per = kw.get("per_regular", REGULAR_SEASON_GAMES) * coverage if season != 2026 else remaining_2026_regular * coverage
                frac = (target - prev) / per if per else 1.0
                week = None if season == 2026 else max(1, min(REGULAR_SEASON_WEEKS, math.ceil(frac * REGULAR_SEASON_WEEKS)))
                return {"season": season, "phase": "regular season", "approx_week": week, "cumulative_at_stage_end": r["cumulative"]}
            return {"season": season, "phase": "playoffs", "approx_week": None, "cumulative_at_stage_end": r["cumulative"]}
        prev = r["cumulative"]
    return {"season": None, "phase": "not reached", "approx_week": None, "cumulative_at_stage_end": rows[-1]["cumulative"]}
