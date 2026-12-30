# Round 5: pre-registered follow-up on the quarterback signal (2026-12-30)

Written and committed after round 4 was read and before any round 5 result was computed. Same window (2009-2015, "development, reused window"), same metric, same runner checks and the same bootstrap as `PREREG_ROUND4_2026-12-30.md`.

**Where round 4 left things.** One of 32 variants survived: `qb_change` (log loss -0.0020 against C1, 95% interval -0.0037 to -0.0001, 6 of 7 seasons, p 0.018; simultaneous upper bound +0.0009, so **not demonstrated**). Rule 6 agreed (season-forward -0.0006), so under rule 5 the new candidate is **N1 = C1 + qb_change**. With one survivor there is no round 4b.

**Comparator:** N1. **Family, K = 5, fixed settings:**

| id | change to N1 | question |
|---|---|---|
| qb_neutral | F1 and qb_change replaced by a margin rating fitted jointly with the starters' values (ridge 10 on the quarterback term), so the rating itself is quarterback-neutral; F9 kept | is it better to take the quarterback out of the rating than to add a correction? |
| n1_form10 | plus last-10 form | round 4's second-best (p 0.12, 4 of 7 seasons: did not survive on its own) |
| n1_margin_head | N1's columns, margin model turned into a probability | learn from margins |
| n1_avg_heads | mean logit of N1 and n1_margin_head | ensemble |
| n1_experience | plus the difference in log career evidence (decayed dropbacks) of the two expected starters | first-time starters |

**Diagnostic, never a candidate:** `oracle_starter`, N1 with the **actual** starter's value in both quarterback columns. It bounds what perfect pregame quarterback news would be worth.

**Rules.** Survivor, demonstrated and freeze rules as in round 4, with N1 as the comparator and at least 5 of 7 seasons. The season-forward check runs over these 5 plus N1. If nothing survives, N1 is final and the search on this window stops: after 37 variants in two rounds, further looks at the same 1,866 games would mostly find noise.
