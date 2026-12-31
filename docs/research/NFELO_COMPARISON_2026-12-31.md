# nfelo's published numbers against ours on the same games (2026-12-31)

Source: `output_data/nfelo_games.csv` from github.com/greerreNFL/nfelo, commit b46bf26 (2026-12-31). Its licence allows reading and analysing the outputs, not running the code; nothing of theirs was run, and their rows are not stored here.
Ours: the saved per-game forecasts of round 6. Script: `experiments/phase3/nfelo_compare/cmp.py`. Development seasons 2011-2021 only; a tie counts as half.

All 2,947 games matched.

| | winners | share | log loss |
|---|---|---|---|
| football model (ours) | 1,931 | 65.52% | 0.6191 |
| betting line | 1,947 | 66.07% | 0.6085 |
| both combined (ours) | 1,950 | 66.17% | 0.6082 |
| nfelo, opening-line version | 1,943 | 65.93% | 0.6105 |
| nfelo, closing-line version | 1,959 | 66.47% | 0.6059 |

nfelo closing minus our combined: +0.31 points of winners, 95% interval -0.28 to +0.91 (weeks resampled); they pick differently on 97 games. Within chance.

The nfelo column is flattered: it is today's model applied back to old seasons, its settings were fitted on years that include these, it reads the betting line, and its history uses the quarterback who actually started (`MODEL_RESEARCH_2026-12-31.md`). It is not used as an input anywhere here, and nothing was chosen or tuned from this comparison.
