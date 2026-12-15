<!-- written by experiments/phase3/benchmarks/straight_up_tune_report.py; development data, not evidence for the 65% target -->

# Tune 2009-2015: B0 classifier (Phase 2 walk-forward probabilities)

Games: 1869 (3 ties excluded; 0 half-credit picks). Target 65%: **met** (point estimate) and **not demonstrated** (one-sided 95% lower bound 64.0%).

Accuracy **65.9%** on 1866 games; Wilson 95% 63.7% to 68.0%; season-week cluster bootstrap 63.7% to 67.9%; Student-t over 7 seasons 63.0% to 68.7%.

Log loss 0.6213; Brier 0.2164; calibration slope 1.060, intercept -0.034.

| season | games | accuracy | Wilson interval |
|---|---|---|---|
| 2009 | 267 | 70.0% | 64.3% to 75.2% |
| 2010 | 267 | 61.4% | 55.5% to 67.1% |
| 2011 | 267 | 64.4% | 58.5% to 69.9% |
| 2012 | 266 | 63.2% | 57.2% to 68.7% |
| 2013 | 266 | 66.5% | 60.7% to 71.9% |
| 2014 | 266 | 68.8% | 63.0% to 74.1% |
| 2015 | 267 | 66.7% | 60.8% to 72.0% |

Home/away: picked home 1258 times (66.9% right), away 608 times (63.7% right); right on 79.2% of home wins and 48.2% of away wins; home teams won 57.0%.

| compared with | games | its accuracy | model minus it | interval | same pick | McNemar (model-only right / other-only right, p) |
|---|---|---|---|---|---|---|
| always_home | 1866 | 57.0% | +8.9 pts | +6.4 to +11.4 | 67.4% | 387 / 221, p = 0.000 |
| market_favourite | 1852 | 66.7% | -0.9 pts | -2.6 to +0.9 | 85.4% | 123 / 142, p = 0.269 |

Market (benchmark only) on 1852 games with a line: accuracy 66.7%, log loss 0.6074 (model 0.6209 on the same games), Brier 0.2101.

# Tune 2009-2015: B0 margin head (sign of mu_m; probability by normal approximation, log loss approximate)

Games: 1869 (3 ties excluded; 0 half-credit picks). Target 65%: **met** (point estimate) and **not demonstrated** (one-sided 95% lower bound 64.2%).

Accuracy **66.0%** on 1866 games; Wilson 95% 63.8% to 68.1%; season-week cluster bootstrap 63.9% to 68.1%; Student-t over 7 seasons 63.6% to 68.4%.

Log loss 0.6215; Brier 0.2165; calibration slope 1.104, intercept -0.020.

| season | games | accuracy | Wilson interval |
|---|---|---|---|
| 2009 | 267 | 70.0% | 64.3% to 75.2% |
| 2010 | 267 | 62.5% | 56.6% to 68.1% |
| 2011 | 267 | 64.8% | 58.9% to 70.3% |
| 2012 | 266 | 63.5% | 57.6% to 69.1% |
| 2013 | 266 | 66.5% | 60.7% to 71.9% |
| 2014 | 266 | 68.0% | 62.2% to 73.4% |
| 2015 | 267 | 66.7% | 60.8% to 72.0% |

Home/away: picked home 1249 times (67.2% right), away 617 times (63.7% right); right on 78.9% of home wins and 48.9% of away wins; home teams won 57.0%.

| compared with | games | its accuracy | model minus it | interval | same pick | McNemar (model-only right / other-only right, p) |
|---|---|---|---|---|---|---|
| always_home | 1866 | 57.0% | +9.1 pts | +6.6 to +11.6 | 66.9% | 393 / 224, p = 0.000 |
| market_favourite | 1852 | 66.7% | -0.6 pts | -2.4 to +1.1 | 85.4% | 125 / 140, p = 0.390 |

Market (benchmark only) on 1852 games with a line: accuracy 66.7%, log loss 0.6074 (model 0.6211 on the same games), Brier 0.2101.
