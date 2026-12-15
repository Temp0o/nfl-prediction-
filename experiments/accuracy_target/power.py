"""Power and sample-size arithmetic for docs/EVALUATION_65_DESIGN.md (statistical advisor, 2026-12-15). Reads no project data. Needs scipy (installed with scikit-learn; not a package dependency).
Power and sample-size arithmetic for the 65% straight-up target. Reads no project data; every input is a planning assumption.

Model: X ~ Binomial(n, p) correct picks in n non-tie games (games independent).
  P(point estimate >= 0.65)  = P(X >= ceil(0.65 n))                       (exact)
  'demonstrated'             = one-sided 95% Clopper-Pearson lower bound >= 0.65
                             <=> exact binomial test of H0: p <= 0.65 rejects at alpha = 0.05
                             <=> X >= x_c, x_c = min{x : P(X >= x | p = 0.65) <= 0.05}
  P(demonstrated)            = P(X >= x_c | p)                              (exact)
"""Power and sample-size arithmetic for docs/EVALUATION_65_DESIGN.md (statistical advisor, 2026-12-15). Reads no project data. Needs scipy (installed with scikit-learn; not a package dependency).

from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats

TARGET = 0.65
ALPHA = 0.05
PS = [0.62, 0.64, 0.65, 0.66, 0.68, 0.70]
NS = [77, 272, 285, 569, 1622, 2191, 3000]


def x_point(n: int) -> int:
    return -(-65 * n // 100)                     # ceil(0.65 n) in integers


def x_crit(n: int) -> int:
    # smallest x with P(X >= x | 0.65) <= alpha; sf(x-1) = P(X >= x)
    for x in range(x_point(n), n + 1):
        if stats.binom.sf(x - 1, n, TARGET) <= ALPHA:
            return x
    return n + 1


def cp_lower(x: int, n: int, a: float = ALPHA) -> float:
    return 0.0 if x == 0 else float(stats.beta.ppf(a, x, n - x + 1))


def wilson_lower(x: int, n: int, z: float = 1.6448536) -> float:
    ph = x / n
    c = ph + z * z / (2 * n)
    r = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return (c - r) / (1 + z * z / n)


print("== Table A: exact binomial, P(point estimate >= 0.65) / P(one-sided 95% CP lower bound >= 0.65) ==")
print("n".rjust(6), " x_c/n(demo)", *[f"p={p:.2f}".rjust(13) for p in PS])
for n in NS:
    xp, xc = x_point(n), x_crit(n)
    row = []
    for p in PS:
        pe = stats.binom.sf(xp - 1, n, p)
        pd = stats.binom.sf(xc - 1, n, p)
        row.append(f"{pe:5.3f} / {pd:5.3f}".rjust(13))
    print(str(n).rjust(6), f"  {xc / n:.4f}  ", *row)

print("\n== Critical observed accuracy for 'demonstrated' (CP exact vs Wilson one-sided 95%) and the 95% half-width at p = 0.66 ==")
for n in NS:
    xc = x_crit(n)
    xw = next(x for x in range(x_point(n), n + 1) if wilson_lower(x, n) >= TARGET)
    hw = 1.96 * math.sqrt(0.66 * 0.34 / n)
    print(f"n={n:5d}  CP: x>={xc} ({xc / n:.4f}), CP lower bound there {cp_lower(xc, n):.4f}; Wilson: x>={xw} ({xw / n:.4f}); "
          f"two-sided 95% half-width at 0.66 = +-{hw * 100:.1f} pts")

print("\n== Games needed for 80% power to show lower bound >= 0.65 (normal approx, one-sided 5%) ==")
za, zb = stats.norm.ppf(1 - ALPHA), stats.norm.ppf(0.8)
for p in [0.66, 0.67, 0.68, 0.70]:
    nreq = ((za * math.sqrt(TARGET * (1 - TARGET)) + zb * math.sqrt(p * (1 - p))) / (p - TARGET)) ** 2
    print(f"true p={p:.2f}: n ~ {nreq:,.0f} games (~{nreq / 285:.1f} seasons incl. playoffs)")

print("\n== Between-season variance sensitivity (normal approx): P(lower bound >= 0.65) when a season effect tau is real but ignored vs accounted for ==")
# accounted for: SE^2 = p(1-p)/n + tau^2/k with k seasons of ~n/k games; ignored: decision rule uses binomial SE but truth varies.
for n, k in [(569, 2), (1622, 6), (2191, 8), (855, 3)]:
    for tau in [0.0, 0.01, 0.02]:
        out = []
        for p in [0.66, 0.68, 0.70]:
            se_true = math.sqrt(p * (1 - p) / n + tau * tau / k)
            se_rule_binom = math.sqrt(TARGET * (1 - TARGET) / n)
            se_rule_infl = math.sqrt(TARGET * (1 - TARGET) / n + tau * tau / k)
            # P(phat - z*se_rule >= 0.65)
            p_ign = 1 - stats.norm.cdf((TARGET + za * se_rule_binom - p) / se_true)
            p_acc = 1 - stats.norm.cdf((TARGET + za * se_rule_infl - p) / se_true)
            out.append(f"p={p:.2f}: {p_ign:.3f}/{p_acc:.3f}")
        # false 'demonstrated' rate at p = 0.65 if tau ignored
        se_true = math.sqrt(TARGET * (1 - TARGET) / n + tau * tau / k)
        fp = 1 - stats.norm.cdf(za * math.sqrt(TARGET * (1 - TARGET) / n) / se_true)
        print(f"n={n:5d} k={k} tau={tau:.2f}  ", "  ".join(out), f"  false-demo rate at p=0.65 if tau ignored: {fp:.3f}")

print("\n== Tune-window overdispersion check (per-season accuracies from committed tune files) ==")
for name, acc, nseason in [("B0 classifier", [0.7004, 0.6142, 0.6442, 0.6316, 0.6654, 0.6880, 0.6667], 266.6),
                           ("B0 margin sign", [0.7004, 0.6255, 0.6479, 0.6353, 0.6654, 0.6805, 0.6667], 266.6),
                           ("market favourite", [0.6891, 0.6592, 0.6629, 0.6466, 0.7068, 0.6729, 0.6292], 266.6)]:
    a = np.array(acc)
    pbar = a.mean()
    binvar = pbar * (1 - pbar) / nseason
    chi = float(((a - pbar) ** 2).sum() / binvar)
    tau2 = max(0.0, a.var(ddof=1) - binvar)
    print(f"{name:17s} mean {pbar:.4f}  sd across seasons {a.std(ddof=1):.4f}  binomial sd {math.sqrt(binvar):.4f}  "
          f"chi2={chi:.2f} on 6 df (p={stats.chi2.sf(chi, 6):.2f})  tau_hat={math.sqrt(tau2):.4f}")

print("\n== Paired comparisons (exact McNemar on discordant games) ==")
# Tune: B0 margin sign vs market favourite, 274 discordant of 1866, B0 right in 131.
b, c = 131, 143
print(f"tune B0(margin sign) vs market: {b} vs {c} of {b + c} discordant; diff = {(b - c) / 1866 * 100:+.2f} pts; "
      f"exact two-sided p = {stats.binomtest(b, b + c, 0.5).pvalue:.3f}")
b2, c2 = round(0.6369529983792545 * 617), 617 - round(0.6369529983792545 * 617)
print(f"tune B0(margin sign) vs always-home: B0 picks away in 617 games, right in {b2}; diff = {(b2 - c2) / 1866 * 100:+.2f} pts; "
      f"exact one-sided p = {stats.binomtest(b2, 617, 0.5, alternative='greater').pvalue:.2e}")
print("SE of the paired accuracy difference vs market, with tune discordance 14.7% and a 47.8/52.2 split:")
for n in [272, 569, 1622, 2191]:
    d = 0.147
    nd = n * d
    se = math.sqrt(nd) / n  # sqrt(b+c)/n approx under near-even split
    print(f"  n={n:5d}: ~{nd:.0f} discordant games, SE ~ {se * 100:.2f} pts, 95% half-width ~ {1.96 * se * 100:.1f} pts "
          f"(tune gap -0.64 pts)")

print("\n== Games needed to detect an accuracy GAIN of a new model over B0 (one-sided McNemar 5%, 80% power) ==")
for d in [0.05, 0.10, 0.15]:
    row = []
    for delta in [0.005, 0.01, 0.02]:
        q = 0.5 + delta / (2 * d)
        if q >= 1:
            row.append(f"gain {delta * 100:.1f}pt: impossible"); continue
        nd = ((za * 0.5 + zb * math.sqrt(q * (1 - q))) / (q - 0.5)) ** 2
        row.append(f"gain {delta * 100:.1f}pt: n~{nd / d:,.0f}")
    print(f"picks differ in {d * 100:.0f}% of games:  " + "   ".join(row))

print("\n== Illustrative mapping log loss -> accuracy for calibrated forecasts (latent logit ~ N(m, s^2)) ==")
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(200)
gh_w = gh_w / gh_w.sum()


def moments(m, s):
    z = m + s * gh_x
    p = 1 / (1 + np.exp(-z))
    ll = float(np.sum(gh_w * -(p * np.log(p) + (1 - p) * np.log(1 - p))))
    acc = float(np.sum(gh_w * np.maximum(p, 1 - p)))
    home = float(np.sum(gh_w * p))
    return ll, acc, home


def solve(ll_target, home=0.57):
    def f(v):
        m, s = v
        ll, _, h = moments(m, s)
        return [ll - ll_target, h - home]
    m, s = optimize.fsolve(f, [0.3, 0.8])
    return m, s, moments(m, s)


for label, ll in [("B0 tune (0.6213)", 0.6213), ("B0 + F1-sized gain (-0.0028)", 0.6213 - 0.0028),
                  ("B0 + v0 oracle-QB gain (-0.0033)", 0.6213 - 0.0033), ("market de-vigged (0.6074)", 0.6074),
                  ("hypothetical 0.600", 0.600), ("hypothetical 0.590", 0.590)]:
    m, s, (l2, acc, h) = solve(ll)
    print(f"{label:34s} log loss {l2:.4f} -> expected accuracy {acc:.4f} (latent sd {s:.3f})")
print("Observed on tune: B0 classifier 0.6586, B0 margin sign 0.6602, market 0.6667 (accuracy is noisier than this mapping).")


print("\n== Prospective design: two pre-declared looks with the one-sided alpha split 0.02 + 0.03 (union bound, total <= 0.05) ==")


def x_crit_a(n, a):
    for x in range(x_point(n), n + 1):
        if stats.binom.sf(x - 1, n, TARGET) <= a:
            return x
    return n + 1


looks = [(570, 0.02), (1770, 0.03)]
for n, a in looks:
    xc = x_crit_a(n, a)
    print(f"look n={n} alpha={a}: demonstrated needs x>={xc} ({xc / n:.4f}); P(demo) at p: " +
          "  ".join(f"{p:.2f}:{stats.binom.sf(xc - 1, n, p):.3f}" for p in PS))
# probability of 'demonstrated' at either look (simulate nested binomial accrual)
rng = np.random.default_rng(1)
for p in PS:
    sims = 200000
    x1 = rng.binomial(570, p, sims)
    x2 = x1 + rng.binomial(1770 - 570, p, sims)
    d = (x1 >= x_crit_a(570, 0.02)) | (x2 >= x_crit_a(1770, 0.03))
    print(f"  p={p:.2f}: P(demonstrated at either look) = {d.mean():.3f}")

print("\n== 'Refuted' = two-sided 95% exact (CP) upper bound < 0.65 ==")
for n in [285, 569, 1622, 1770, 2191]:
    # largest x with CP upper bound (0.975 quantile) < 0.65
    xs = [x for x in range(0, n + 1) if (1.0 if x == n else stats.beta.ppf(0.975, x + 1, n - x)) < TARGET]
    xr = max(xs) if xs else -1
    print(f"n={n:5d}: refuted if x<={xr} ({xr / n:.4f}); P(refuted) at p: " +
          "  ".join(f"{p:.2f}:{stats.binom.cdf(xr, n, p):.3f}" for p in PS))

print("\n== Holm best-of-3 on validation (one-sided alpha 0.05/3) ==")
xc = x_crit_a(569, 0.05 / 3)
print(f"n=569 alpha=0.0167: demonstrated needs x>={xc} ({xc / 569:.4f})")
print("\n== Multiplicity across tiers: P(some tier shows CP lower bound >= 0.65) at true p = 0.65 (independent samples) ==")
for tiers in [[569, 1622], [569, 1622, 570], [569, 570]]:
    ps = [stats.binom.sf(x_crit(n) - 1, n, TARGET) for n in tiers]
    print(tiers, "per-tier", [round(v, 3) for v in ps], "any:", round(1 - np.prod([1 - v for v in ps]), 3))
