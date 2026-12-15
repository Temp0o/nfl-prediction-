<!-- written by experiments/phase3/benchmarks/straight_up_tune_report.py; development data, not evidence for the 65% target -->

# Tune 2009-2015: B0 classifier (Phase 2 walk-forward probabilities)

**Headline:** picked 1229 of 1866 non-tie games correctly (65.9%, exact 95% CI 63.7% to 68.0%); evidence tier: development. 65% target: **no label (development data; design 2.7)**.

Games 1869; ties excluded 3 (ties as half right: 65.8%); exact-0.5 probabilities (picked home) 0. One-sided 95% lower bounds: exact 64.0%, cluster bootstrap 64.1%. Cluster bootstrap 95% 63.7% to 67.9%; Student-t over 7 seasons (descriptive) 63.0% to 68.7%. The intervals describe these seasons; projecting to future seasons adds between-season variance.

Log loss 0.6213 (0.6068 to 0.6367); Brier 0.2164 (0.2096 to 0.2229); calibration slope 1.060, intercept -0.034; ECE 0.0184; mean predicted home win 57.4% vs observed 57.0%.

| season | games | accuracy | exact interval | log loss | Brier | always home | market favourite |
|---|---|---|---|---|---|---|---|
| 2009 | 267 | 70.0% | 64.2% to 75.5% | 0.5970 | 0.2051 | 57.3% | 68.9% |
| 2010 | 267 | 61.4% | 55.3% to 67.3% | 0.6550 | 0.2318 | 55.4% | 65.9% |
| 2011 | 267 | 64.4% | 58.4% to 70.2% | 0.6109 | 0.2121 | 57.3% | 66.3% |
| 2012 | 266 | 63.2% | 57.1% to 69.0% | 0.6279 | 0.2198 | 57.1% | 64.7% |
| 2013 | 266 | 66.5% | 60.5% to 72.2% | 0.6178 | 0.2154 | 59.8% | 70.7% |
| 2014 | 266 | 68.8% | 62.9% to 74.3% | 0.5990 | 0.2065 | 57.5% | 67.3% |
| 2015 | 267 | 66.7% | 60.7% to 72.3% | 0.6411 | 0.2238 | 54.3% | 62.9% |

Home/away: picked home 1258 times (66.9% right), away 608 times (63.7% right); right on 79.2% of home wins and 48.2% of away wins. Regular season 1789 games (65.6%), playoffs 77 (71.4%).

By confidence band (all bands together; no band is a headline): 0.5-0.6: 689 games, 56.6%; 0.6-0.7: 610 games, 65.1%; 0.7-0.8: 407 games, 74.7%; 0.8-1.0: 160 games, 86.2%.

| compared with | games | its accuracy | model minus it | interval | same pick | McNemar (model-only right / other-only right, p) |
|---|---|---|---|---|---|---|
| always_home | 1866 | 57.0% | +8.9 pts | +6.5 to +11.4 | 67.4% | 387 / 221, p = 0.000 |
| market_favourite | 1866 | 66.7% | -0.8 pts | -2.5 to +0.9 | 85.4% | 129 / 144, p = 0.397 |

Market (benchmark only, unknown (probably closing): an upper-bound benchmark): pick on 1866 games (0 half credit), accuracy 66.7%; log loss 0.6074 vs the model's 0.6209 on the 1852 games with a moneyline; Brier 0.2101.

# Tune 2009-2015: B0 margin head (sign of mu_m; probability by normal approximation, log loss approximate)

**Headline:** picked 1232 of 1866 non-tie games correctly (66.0%, exact 95% CI 63.8% to 68.2%); evidence tier: development. 65% target: **no label (development data; design 2.7)**.

Games 1869; ties excluded 3 (ties as half right: 66.0%); exact-0.5 probabilities (picked home) 0. One-sided 95% lower bounds: exact 64.2%, cluster bootstrap 64.2%. Cluster bootstrap 95% 63.9% to 68.1%; Student-t over 7 seasons (descriptive) 63.6% to 68.4%. The intervals describe these seasons; projecting to future seasons adds between-season variance.

Log loss 0.6215 (0.6074 to 0.6364); Brier 0.2165 (0.2099 to 0.2228); calibration slope 1.104, intercept -0.020; ECE 0.0210; mean predicted home win 56.8% vs observed 57.0%.

| season | games | accuracy | exact interval | log loss | Brier | always home | market favourite |
|---|---|---|---|---|---|---|---|
| 2009 | 267 | 70.0% | 64.2% to 75.5% | 0.5994 | 0.2061 | 57.3% | 68.9% |
| 2010 | 267 | 62.5% | 56.4% to 68.4% | 0.6524 | 0.2306 | 55.4% | 65.9% |
| 2011 | 267 | 64.8% | 58.7% to 70.5% | 0.6111 | 0.2121 | 57.3% | 66.3% |
| 2012 | 266 | 63.5% | 57.4% to 69.3% | 0.6275 | 0.2195 | 57.1% | 64.7% |
| 2013 | 266 | 66.5% | 60.5% to 72.2% | 0.6185 | 0.2157 | 59.8% | 70.7% |
| 2014 | 266 | 68.0% | 62.1% to 73.6% | 0.6026 | 0.2079 | 57.5% | 67.3% |
| 2015 | 267 | 66.7% | 60.7% to 72.3% | 0.6392 | 0.2234 | 54.3% | 62.9% |

Home/away: picked home 1249 times (67.2% right), away 617 times (63.7% right); right on 78.9% of home wins and 48.9% of away wins. Regular season 1789 games (65.8%), playoffs 77 (70.1%).

By confidence band (all bands together; no band is a headline): 0.5-0.6: 731 games, 57.9%; 0.6-0.7: 631 games, 65.3%; 0.7-0.8: 367 games, 76.0%; 0.8-1.0: 137 games, 86.1%.

| compared with | games | its accuracy | model minus it | interval | same pick | McNemar (model-only right / other-only right, p) |
|---|---|---|---|---|---|---|
| always_home | 1866 | 57.0% | +9.1 pts | +6.6 to +11.6 | 66.9% | 393 / 224, p = 0.000 |
| market_favourite | 1866 | 66.7% | -0.6 pts | -2.3 to +1.1 | 85.3% | 131 / 143, p = 0.506 |

Market (benchmark only, unknown (probably closing): an upper-bound benchmark): pick on 1866 games (0 half credit), accuracy 66.7%; log loss 0.6074 vs the model's 0.6211 on the 1852 games with a moneyline; Brier 0.2101.
