"""How informative is the J3 gate at a small dependence? A pass-rate model (no real outcome is read; game counts only).

J3 passes when the dependence-preserving joint score beats the independent-marginals comparator as a point estimate. To first order the expected gain of
using an estimated residual correlation c instead of 0, in a season whose residuals have correlation r, is proportional to c * (2r - c) (the second-order
expansion of the bivariate-normal log score). The real gate uses the energy score; that it has the same sign behaviour at small correlations is ASSUMED here, not shown. Residuals are ASSUMED independent, unit-variance bivariate normal and c is a plain sample correlation (the real residuals are
heteroskedastic: tercile variance ratio 1.2). Here each replicate draws bivariate-normal
residual pairs with true correlation rho for every season 2003-2015 (the real game counts), estimates c for each tune season S from the expanding pool
2003..S-1 exactly as the study does, measures r on season S, and calls J3 a pass if sum_S n_S * c_S * (2 r_S - c_S) > 0.
It is a MODEL of the gate's power, not a re-run of it. Run: PYTHONPATH=. python experiments/phase3/s5/j3_pass_rate.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COUNTS = {2003: 267, 2004: 267, 2005: 267, 2006: 267, 2007: 267, 2008: 267,                 # warm-up pool: 1,602 games (the study's pool size for 2009)
          2009: 267, 2010: 267, 2011: 267, 2012: 267, 2013: 267, 2014: 267, 2015: 267}       # tune: 1,869 games; per-season pool sizes 1602..3204 as in the report
TUNE = list(range(2009, 2016))


def pass_rate(rho: float, reps: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    passes = 0
    for _ in range(reps // 500):
        sums = {}
        for s, n in COUNTS.items():                                            # 500 replicates at a time
            x = rng.standard_normal((500, n))
            y = rho * x + np.sqrt(1 - rho ** 2) * rng.standard_normal((500, n))
            sums[s] = (x.sum(1), y.sum(1), (x * x).sum(1), (y * y).sum(1), (x * y).sum(1), n)

        def corr(seasons):
            sx, sy, sxx, syy, sxy, n = (sum(sums[s][k] for s in seasons) for k in range(6))
            cov = sxy - sx * sy / n
            return cov / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
        total = 0.0
        for s in TUNE:
            c = corr([t for t in COUNTS if t < s])
            r = corr([s])
            total = total + COUNTS[s] * c * (2 * r - c)
        passes += int((total > 0).sum())
    return passes / reps


if __name__ == "__main__":
    out = {"model": __doc__.strip().splitlines()[0], "reps": 20000, "seed": 20261215,
           "pass_rate": {f"{rho:.3f}": pass_rate(rho, 20000, 20261215 + i) for i, rho in enumerate((0.0, 0.045, 0.10))}}
    pr = out["pass_rate"]
    out["likelihood_ratio_of_a_pass_rho_0.045_vs_0"] = pr["0.045"] / pr["0.000"]
    out["likelihood_ratio_of_a_fail_rho_0_vs_0.045"] = (1 - pr["0.000"]) / (1 - pr["0.045"])
    (HERE / "j3_pass_rate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
