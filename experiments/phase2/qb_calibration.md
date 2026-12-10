# Step 6 gate: expected-starter probabilities

Scores P(carry-forward starter c1 starts) and the mixture coverage against the ACTUAL starters (labels only). Gate (declared in advance, final cutoff, tune and confirm): G1 log loss below the constant earlier-seasons rate; G2 calibration slope in [0.8, 1.25]; G3 |mean p - observed| <= 0.01; G4 |mean(p1+p2) - observed coverage| <= 0.015. The early cutoff is reported, not gated.

**tune, final cutoff: PASS** (G1 True, G2 True, G3 True, G4 True)
**confirm, final cutoff: FAIL** (G1 True, G2 True, G3 False, G4 True)

**Gate overall: FAIL**

## early cutoff, tune window

| n | observed c1 starts | mean p1 | log loss | baseline | gain | Brier | baseline Brier | slope | intercept | coverage pred | coverage obs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3738 | 0.8909 | 0.8796 | 0.3336 | 0.3466 | 0.0130 | 0.0942 | 0.0976 | 1.031 | 0.056 | 0.9264 | 0.9428 |

By injury category of c1 (`unknown` = no usable report: never read as healthy)

| category | n | mean p1 | observed c1 starts | mean p1+p2 | observed c1 or c2 |
|---|---|---|---|---|---|
| out_doubtful | 1 | 0.0500 | 0.0000 | 0.5336 | 0.0000 |
| practice_flag | 1 | 0.8753 | 0.0000 | 0.9362 | 0.0000 |
| not_listed | 38 | 0.9522 | 1.0000 | 0.9706 | 1.0000 |
| unknown | 3698 | 0.8791 | 0.8902 | 0.9261 | 0.9427 |

Reliability of p1

| p1 bin | n | mean p1 | observed |
|---|---|---|---|
| (-0.001, 0.1] | 1 | 0.0500 | 0.0000 |
| (0.6, 0.7] | 221 | 0.6803 | 0.6742 |
| (0.8, 0.9] | 2201 | 0.8852 | 0.9028 |
| (0.9, 1.0] | 1315 | 0.9044 | 0.9080 |

Per season

| season | n | observed | mean p1 | log-loss gain | slope |
|---|---|---|---|---|---|
| 2009 | 534 | 0.8876 | 0.8784 | 0.0126 | 1.049 |
| 2010 | 534 | 0.8577 | 0.8761 | 0.0030 | 0.626 |
| 2011 | 534 | 0.8914 | 0.8752 | 0.0213 | 1.487 |
| 2012 | 534 | 0.9232 | 0.8793 | 0.0233 | 1.598 |
| 2013 | 534 | 0.9007 | 0.8816 | 0.0055 | 0.697 |
| 2014 | 534 | 0.8970 | 0.8824 | 0.0137 | 1.073 |
| 2015 | 534 | 0.8783 | 0.8841 | 0.0115 | 0.940 |

## early cutoff, confirm window

| n | observed c1 starts | mean p1 | log loss | baseline | gain | Brier | baseline Brier | slope | intercept | coverage pred | coverage obs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3244 | 0.8822 | 0.8838 | 0.3505 | 0.3626 | 0.0121 | 0.1001 | 0.1039 | 0.999 | -0.013 | 0.9294 | 0.9404 |

By injury category of c1 (`unknown` = no usable report: never read as healthy)

| category | n | mean p1 | observed c1 starts | mean p1+p2 | observed c1 or c2 |
|---|---|---|---|---|---|
| practice_flag | 3 | 0.6939 | 0.0000 | 0.8420 | 0.6667 |
| listed_ok | 4 | 0.8981 | 0.7500 | 0.9476 | 0.7500 |
| not_listed | 51 | 0.9319 | 0.7647 | 0.9608 | 0.9020 |
| unknown | 3186 | 0.8832 | 0.8851 | 0.9289 | 0.9415 |

Reliability of p1

| p1 bin | n | mean p1 | observed |
|---|---|---|---|
| (0.6, 0.7] | 192 | 0.6764 | 0.6302 |
| (0.7, 0.8] | 1 | 0.7599 | 0.0000 |
| (0.8, 0.9] | 407 | 0.8463 | 0.8649 |
| (0.9, 1.0] | 2644 | 0.9047 | 0.9036 |

Per season

| season | n | observed | mean p1 | log-loss gain | slope |
|---|---|---|---|---|---|
| 2016 | 534 | 0.8895 | 0.8837 | 0.0048 | 0.671 |
| 2017 | 534 | 0.8895 | 0.8833 | 0.0061 | 0.767 |
| 2018 | 534 | 0.9045 | 0.8840 | 0.0237 | 1.532 |
| 2019 | 534 | 0.8839 | 0.8851 | 0.0112 | 0.974 |
| 2020 | 538 | 0.8773 | 0.8833 | 0.0045 | 0.711 |
| 2021 | 570 | 0.8509 | 0.8833 | 0.0217 | 1.309 |

## final cutoff, tune window

| n | observed c1 starts | mean p1 | log loss | baseline | gain | Brier | baseline Brier | slope | intercept | coverage pred | coverage obs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3738 | 0.8967 | 0.8879 | 0.2473 | 0.3327 | 0.0855 | 0.0662 | 0.0927 | 1.083 | -0.045 | 0.9355 | 0.9463 |

By injury category of c1 (`unknown` = no usable report: never read as healthy)

| category | n | mean p1 | observed c1 starts | mean p1+p2 | observed c1 or c2 |
|---|---|---|---|---|---|
| out_doubtful | 94 | 0.0140 | 0.0000 | 0.4743 | 0.4070 |
| questionable | 82 | 0.6515 | 0.5244 | 0.8131 | 0.7407 |
| practice_flag | 50 | 0.8624 | 0.9000 | 0.9126 | 0.9400 |
| listed_ok | 389 | 0.9620 | 0.9769 | 0.9793 | 0.9923 |
| not_listed | 2565 | 0.9191 | 0.9310 | 0.9506 | 0.9637 |
| unknown | 558 | 0.8766 | 0.8889 | 0.9331 | 0.9479 |

Reliability of p1

| p1 bin | n | mean p1 | observed |
|---|---|---|---|
| (-0.001, 0.1] | 94 | 0.0140 | 0.0000 |
| (0.5, 0.6] | 58 | 0.5576 | 0.5345 |
| (0.6, 0.7] | 175 | 0.6842 | 0.6971 |
| (0.7, 0.8] | 29 | 0.7533 | 0.6552 |
| (0.8, 0.9] | 1029 | 0.8906 | 0.9077 |
| (0.9, 1.0] | 2353 | 0.9465 | 0.9545 |

Per season

| season | n | observed | mean p1 | log-loss gain | slope |
|---|---|---|---|---|---|
| 2009 | 534 | 0.8933 | 0.8846 | 0.0153 | 1.299 |
| 2010 | 534 | 0.8577 | 0.8423 | 0.0933 | 1.200 |
| 2011 | 534 | 0.9064 | 0.8936 | 0.0762 | 1.241 |
| 2012 | 534 | 0.9251 | 0.9008 | 0.0993 | 1.366 |
| 2013 | 534 | 0.9045 | 0.8878 | 0.1275 | 0.918 |
| 2014 | 534 | 0.9026 | 0.9107 | 0.0833 | 1.061 |
| 2015 | 534 | 0.8876 | 0.8952 | 0.1035 | 0.876 |

## final cutoff, confirm window

| n | observed c1 starts | mean p1 | log loss | baseline | gain | Brier | baseline Brier | slope | intercept | coverage pred | coverage obs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3244 | 0.8884 | 0.9002 | 0.2703 | 0.3499 | 0.0796 | 0.0741 | 0.0992 | 0.891 | 0.069 | 0.9414 | 0.9435 |

By injury category of c1 (`unknown` = no usable report: never read as healthy)

| category | n | mean p1 | observed c1 starts | mean p1+p2 | observed c1 or c2 |
|---|---|---|---|---|---|
| out_doubtful | 74 | 0.0003 | 0.0000 | 0.4495 | 0.4328 |
| questionable | 98 | 0.5798 | 0.6429 | 0.7541 | 0.7684 |
| practice_flag | 58 | 0.8859 | 0.8276 | 0.9369 | 0.9310 |
| listed_ok | 463 | 0.9747 | 0.9590 | 0.9852 | 0.9805 |
| not_listed | 2547 | 0.9256 | 0.9121 | 0.9552 | 0.9571 |
| unknown | 4 | 0.7920 | 1.0000 | 0.8955 | 1.0000 |

Reliability of p1

| p1 bin | n | mean p1 | observed |
|---|---|---|---|
| (-0.001, 0.1] | 74 | 0.0003 | 0.0000 |
| (0.5, 0.6] | 80 | 0.5735 | 0.6875 |
| (0.6, 0.7] | 204 | 0.6753 | 0.6225 |
| (0.8, 0.9] | 60 | 0.8864 | 0.8333 |
| (0.9, 1.0] | 2826 | 0.9495 | 0.9377 |

Per season

| season | n | observed | mean p1 | log-loss gain | slope |
|---|---|---|---|---|---|
| 2016 | 534 | 0.8951 | 0.8958 | 0.0919 | 0.799 |
| 2017 | 534 | 0.8933 | 0.9078 | 0.0605 | 0.789 |
| 2018 | 534 | 0.9120 | 0.9092 | 0.0831 | 1.209 |
| 2019 | 534 | 0.8914 | 0.9050 | 0.0638 | 0.844 |
| 2020 | 538 | 0.8829 | 0.8907 | 0.0800 | 0.712 |
| 2021 | 570 | 0.8579 | 0.8931 | 0.0971 | 1.031 |
