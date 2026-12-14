# Phase 3 G2c: estimated availability (D12), missed-window record (D13) and the automation proposal (D14)

Container date 2026-12-11. Branch `claude/serene-gauss-rviang`; `origin/main` = `4388a70`, untouched (an ancestor of HEAD).
**`official_enabled = false` in `config/serving.toml` is unchanged and was not committed as `true`. No official entry exists. No unattended issuer was implemented.**
**Addendum of 2026-12-14 (section 7): the owner decided that windows held by D10 are not missed windows and are not to be closed or recorded; D14 decisions are recorded; still nothing implemented and no closure written.**
No reserved window was scored or read in this stage (validation 2022-23, contaminated 2024-25, 2026 informational): the work reads schedule, kickoff, game day, availability times and ledger structure only.

G2b was approved including D11. The owner's three decisions of 2026-12-11 and where each is answered:

| Owner decision | Result | Where |
|---|---|---|
| 1. Estimated historical records may be used only with a conservative upper bound on their possible availability that is strictly before as_of; a point timestamp is not enough; otherwise withhold; keep estimated provenance identifiable | **D12 implemented and tested.** Bound = latest possible kickoff + 24 h + 36 h; unbounded or not strictly before as_of => the prediction (provisional or official) is **withheld**; every estimated record is listed by id in the extract | section 1 |
| 2. A persistent audit record for games that pass kickoff with no official entry, impossible to backdate or create retroactively as an official prediction; test tampering and missed-window handling | **D13 implemented and tested.** `window_closed` entry kind in each role's hash chain; real clock only; refuses before kickoff, after an official entry, or when the ledger did not exist at kickoff; once written the ledger refuses every later entry for that game and kickoff. **No real record was written** (section 2.6) | section 2 |
| 3. Automate refresh and issuance on the home server with per-game cutoff handling, validation, failure notifications, fail-closed; propose architecture and safeguards first; no unattended issuer yet | **Proposal written, nothing implemented or scheduled:** `docs/PHASE3_AUTOMATION.md` | section 3 |

## 0. What changed since G2b (so you can review the diff)

* **Config:** `config/phase3.toml` gets `[availability.estimated]` (`max_event_hours = 24`, `lag_hours = 36`, `kickoff_slack_hours = 36`) and `[plan] amended = "2026-12-11"`. `nflpred/phase3_config.py` validates that they are at least as loose as the Phase 1 rule (floors `max_event_hours >= 8`, `lag_hours >= 36`, `kickoff_slack_hours >= 36`; the configured 24/36/36 sit at or above them), so a tighter bound cannot be configured in by accident.
* **Provenance:** `nflpred/features/provenance.py::estimated_upper_bound` and new provenance-table columns (bound, unbounded flag, estimated ids for Elo sources and for the roof/indoor history).
* **Engine:** extract version 2 with an `availability` block; `estimated_bound_problem` and `EstimatedAvailabilityError` (a `MissingInputError`, so the existing guard turns it into a withheld outcome); version 1 extracts stay readable and recomputable.
* **Serving:** `extract.py`, `shadow_f1.py` (rating inputs), `ledger.py` (`close_window`, post-closure refusal, version 2 requirement for official), new `windows.py` (`close_due`), `audit.py` (`audit_windows`, bound re-check), `eligibility.py` (O13), `rules.py` (O13, W7, W8, A1), `shadow_status.py`, `cli_predict.py` (`close-windows`; `audit --current-snapshot` also checks schedule completeness).
* **Docs:** `docs/PHASE3_PLAN.md` (D12, D13, D14 rows; P2 row; section 5 and 9.2 text; `window_closed` fields), `docs/ARCHITECTURE.md` status line, `docs/PHASE3_AUTOMATION.md` (new).
* **Tests:** `tests/test_phase3_estimated.py` (new), `tests/test_phase3_windows.py` (new), additions to `test_phase3_engine.py`, `test_phase3_official_gate.py`, `test_phase3_real_data.py`, `test_phase3_architecture.py` (`windows.py` added to the set of modules allowed to know about ledgers).
* **Frozen and verified unchanged:** `src/*`, `baseline_v0.py`, `tests/golden/*`, `config/default.toml`, `config/phase2.toml` (diff vs `b6392f4` empty); `nflpred/data/` differs from `4388a70` only by the G2b D9-B change (`download.py`, `settings.py`); B0 (`mdl-af84bea4ab0af6973ade`) and F1 (`mdl-69cccb3665bc07eb5327`) artifacts and the two ledgers are unmodified.

**Disclosure (config hash).** Adding a section to `config/phase3.toml` changes `Phase3Cfg.hash()` from `e68589747fa5` to `f8dd04fabbae`. Nothing compares that hash with a stored value; the live artifacts and ledger entries do not embed it, and the live artifacts are untouched. Any future artifact refit would carry the new hash.

## 1. D12: estimated historical availability (decision 1)

### 1.1 The rule

An *estimated* record is one whose availability time is derived from a rule instead of an observed timestamp (here: a game's end time estimated as kickoff plus a fallback duration; Phase 1 `result_available_basis = rule_kickoff_plus_fallback`, mapped to the Phase 3 basis `rule_event_lag_estimated`; all in seasons 1999-2018). A point estimate says when the record *probably* became known; it does not bound when it *could have* become known. The rule therefore uses an upper bound:

```
latest_kickoff = stored kickoff                                          (kickoff_estimated = false)
               = max(stored default kickoff, game day 00:00 UTC + 36 h)  (kickoff_estimated = true)
bound          = latest_kickoff + 24 h (longest plausible game incl. delays) + 36 h (longest plausible publication lag)
usable at as_of  <=>  bound is computable  and  bound < as_of  (strictly)
```

If the bound cannot be computed (missing kickoff or game day) it is **unbounded**. Unbounded or not strictly before as_of => `EstimatedAvailabilityError`: the prediction is **withheld** (provisional or official; no ledger entry). It is not downgraded, not imputed, not retried with a different input.

Where it is applied: the Elo source records (every game whose result feeds a team's rating through the last-game result), the roof-history records behind the indoor prior, and, for the shadow only, the rating inputs. For the Elo recursion's earlier games the bound is implied (a team plays at most once in three days, so every earlier game in a chain ended before the one checked), which is documented in the plan and reasoning rather than re-checked per game; the code checks the sources, the indoor prefix and the rating inputs.

The constants are **conservative assumptions, not observations**: the longest observed last-play duration is 7.53 h (1.97-7.53 h over seasons <= 2021, plausible 1.5-8 h filter), so 24 h is more than three times the observed maximum; 36 h is deliberately generous for a publication lag; the 36 h kickoff slack covers any local kickoff time on earth for a game with a flagged (default) kickoff. They are loaded from `config/phase3.toml` and cannot be set below the floors above.

### 1.2 Provenance stays identifiable

Extract version 2 carries `availability.estimated = {n, records: {elo_home, elo_away, indoor, rating}, n_unbounded, max_upper_bound, binding_game_id}`: every estimated record is listed **by id**, with the single binding game, so any entry can be audited back to which estimated records it used. `provenance_summary.n_estimated_inputs` stays and is checked against the listed count.

### 1.3 Real data

| Measure | Value |
|---|---|
| Estimated game-end records in the history | 1,600 (seasons 1999-2018: 259 with a flagged default kickoff, all 1999; 1,341 with a stored kickoff, 2000-2018) |
| Records whose bound is computable and >= the point estimate | 1,600 of 1,600 |
| Latest bound of any estimated record | before 2019-01-01 |
| Upcoming games with a version 2 extract | 79 of 79 |
| Estimated roof-history inputs behind them (listed by id) | 2,250 (e.g. 29 for MIN@NE) |
| Estimated Elo source records behind them | 0 |
| Unbounded | 0 |
| Latest bound among the 79 games | 2005-12-22 |

So on today's data nothing is withheld by D12; the rule bites only if a bound cannot be established, which the tests exercise (section 4).

### 1.4 Legacy entries

The 158 existing provisional entries (79 per role) carry version 1 extracts, written before D12. They stay readable, recomputable and valid as provisional entries. They can **never** be official: the ledger refuses an official entry with a version 1 extract (write rule W7), and the audit reports an official entry with a version 1 extract as an error. The audit reports their count as an info line. New provisional entries are version 2.

## 2. D13: persistent missed-window record (decision 2)

### 2.1 What it is

A `window_closed` entry in the same per-role hash chain as the predictions. It is **not a prediction**: it has no outputs, no status and no as_of, so it cannot be mistaken for, or converted into, an official entry. Fields are in `docs/PHASE3_PLAN.md` section 9.2.

### 2.2 How it cannot be backdated or created retroactively

| Attack | Defence | Test |
|---|---|---|
| Record a closure before kickoff (to pre-empt a window) | `close_window` has no time parameter, reads the real clock, and refuses before kickoff | `test_a_window_cannot_be_closed_while_it_is_still_open`; `test_the_close_command_has_no_way_to_set_a_time` |
| Write a closure with an earlier time | no time argument; the audit requires entry times to be monotone across the chain | `test_entries_dated_out_of_order_are_an_audit_error` |
| Record a closure for a game that has an official entry | refused inside the file lock | `test_a_game_with_an_official_entry_has_no_missed_window_to_record` |
| Record a closure for a game that kicked off before the ledger existed (then claim it was "closed") | refused: no registration before kickoff | `test_a_game_that_kicked_off_before_the_ledger_began_never_had_a_window_here` |
| Write a closure on a simulated clock into the real ledger path | the repository-directory real-clock guard of the ledger applies | `test_only_the_real_clock_may_write_a_closure_to_the_repository_ledger_directory` |
| Write an official entry for the game after it closed | the ledger refuses any entry for that (game, kickoff) after a closure, whatever the clock says | `test_after_the_closure_nothing_more_can_be_recorded_..._even_if_the_clock_is_wound_back` |
| Reschedule trick: reuse a closed game id with a different kickoff | closure is keyed by (game, kickoff); a moved kickoff is a fresh window, a closure for the old kickoff stays | `test_a_rescheduled_game_gets_a_fresh_window_for_its_new_kickoff_only` |
| Edit, delete or reorder lines | hash chain; git-prefix check against the committed copy (tail deletion) | `test_editing_deleting_or_reordering_a_closure_breaks_the_chain`; `test_dropping_the_last_closure_is_caught_against_the_committed_version` |
| Forge a closure (before kickoff, wrong counts, wrong reason, wrong cutoff) | `audit_windows` re-derives each closure and errors | `test_a_closure_forged_before_kickoff_is_an_audit_error`; `test_a_closure_whose_counts_or_reason_do_not_match_the_ledger_is_an_audit_error` |
| Hand-append an official entry after a closure with a valid chain | audit finds a prediction after the closure | `test_an_official_entry_smuggled_in_after_a_closure_is_an_audit_error_even_with_a_valid_chain` |
| Duplicate closures | audit error; writing is idempotent | `test_closing_is_idempotent_and_leaves_the_file_untouched` (duplicates are an audit error) |

### 2.3 Audit behaviour

* Re-derives every closure (recorded >= kickoff, cutoff arithmetic, counts taken from the chain, reason matches `official_enabled`, no official entry for that kickoff, no prediction after it, no duplicate, entry times monotone, kickoff after the ledger began).
* **Unrecorded windows (as built in G2c; superseded in part by D15, section 7):** a game that kicked off with no official entry and no closure is a **warning while `official_enabled` is false** and an **error once it is true**. D15 says a window held by D10 is intentional, not a finding; the audit wording and the held-window branch of `close-windows` are therefore due to change, with your approval.
* With the schedule (`audit --current-snapshot`), it also finds games that kicked off with no entry of any kind (a game the issuer never saw).
* Rule A1 (audit-only) in the rules table records this.

### 2.4 Command

`python -m nflpred predict close-windows --snapshot S [--dry-run]` closes every game that has kicked off and has no official entry, in both roles, and prints per role: would close / already closed / has an official entry / refused. Idempotent; nothing is ever written for a game still in its window.

### 2.5 Shadow status

`shadow_status` reports `windows_closed_without_official_primary/_shadow`. Closures do not enter the shadow-versus-B0 comparison counts.

### 2.6 What I did **not** do (your call)

No real closure was written to `experiments/ledger/*.jsonl`. A real closure would be a permanent, hash-chained, pushed record, and the ledger files are append-only evidence; you asked to review before the automation exists, so I only ran the command with `--dry-run` on the real schedule (0 games had kicked off at 00:48Z; Thursday's MIN@NE kicks off at 01:15Z). **Superseded on 2026-12-14 (D15): do not run it for real while issuance is held.** A window passed under the hold is a held window, not a missed one, and gets no record. Missed-window recording starts only after the automation is reviewed and tested, official issuance is enabled and the live rollout has started, and only for windows the system was expected to issue.

## 3. D14: the automation proposal (decision 3)

`docs/PHASE3_AUTOMATION.md`: the architecture (stateless per-minute tick, per-slot state machine, planner/preflight/steps/state/notify modules, no new dependencies), per-game cutoff handling (slots by distinct cutoff, start at cutoff + 2 min, retries every 4 min, hard stop 3 min before the earliest kickoff, flex handled by re-planning every tick), the fail-closed matrix (clock, code pin, config, audit, disk, network, validation, torn ledger, crash at any step), the notification design (events, severities, chain heads in notifications, external dead-man's switch), durability (a dedicated live branch with a push-only deploy key, never `main`), access control (dedicated account, root-owned approved-commit file and HALT kill switch), a five-stage rollout with acceptance criteria and the fault-injection test plan. **Nothing in it is implemented or scheduled.**

The eight decisions asked for in its section 11 were answered on 2026-12-14 and are recorded there (section 7 below). One small implementation consequence is flagged there: a window-scoped issue mode (`--scope window`) so a cycle writes only games whose window is open.

## 4. Tests and checks

| Check | Result |
|---|---|
| `tests/test_phase3_estimated.py` (new) | 22 tests: rule arithmetic and flagged kickoff, config floors, engine withheld paths each with a negative control, extract builder on a synthetic league (Elo sources, roof ids, rating inputs), forged bound in the audit, ledger refuses a moved bound, legacy version 1 never official |
| `tests/test_phase3_windows.py` (new) | 24 tests (section 2.2 plus `close_due`, schedule completeness, warn-versus-error, shadow-status isolation) |
| Real-data additions | 2 tests: all 1,600 estimated records bounded and before 2019; the 79 upcoming games list 2,250 estimated inputs with 0 unbounded |
| Official gate (`test_phase3_official_gate.py`) | O13 added to the one-control-per-rule check; the rules-table tests check that every enforcement point and every named proving test of O1-O13, W1-W8 and A1 exists, and that every reason code `decide_status` can emit is listed |
| Full suite | **656 passed** in 7 min 38 s (609 at G2b, +47). One further test (`test_a_window_recorded_as_closed_twice_is_an_audit_error`) was added after that run; the windows file re-ran separately: 24 passed, so 657 in total |
| `python -m nflpred baseline verify` | 28/28 configurations reproduce the original results (bitwise, max abs diff 0) |
| `python -m nflpred predict audit --current-snapshot snap-ec4fab2fb7936adb` | 0 errors, 0 warnings (info: 0 windows closed; 79 version 1 extracts per role, provisional only) |
| `predict close-windows --snapshot snap-ec4fab2fb7936adb --dry-run` | would close 0 in both roles (no game had kicked off) |
| `predict issue --snapshot snap-ec4fab2fb7936adb --dry-run` | 79 per role would be written as provisional, 0 withheld; nothing written |
| Frozen-file diffs vs `b6392f4` | empty |
| `official_enabled` | `false`; no change to it exists in the working tree or in any commit |

The updated rule table is `g2c_rules.txt` (output of `python -m nflpred predict rules`): 13 status rules, 8 write rules, 1 audit-only rule, each with its reason code, where it is enforced and the tests that prove it.

## 5. Honest limits

* The bound constants are conservative **assumptions** (24 h, 36 h, 36 h), not measurements; they are loosest-safe by construction and cannot be tightened in config. The longest observed duration (7.53 h) is the only evidence behind "24 h is enough".
* The Elo recursion's earlier games are bounded by an argument (spacing of a team's games), not by a per-game check; the code checks the source records, the indoor prefix and the rating inputs.
* Detection of "a game that kicked off and nothing was ever recorded" needs the schedule (`audit --current-snapshot`); a plain audit sees only games that have at least one entry.
* A closure is keyed by (game, kickoff). If the league moves a game's kickoff, the old closure stays and the new kickoff is a new window; the audit treats the two separately.
* `window_closed` is a new entry kind. Any outside reader of the ledger must ignore kinds it does not know (the project's own readers do; a test pins that `shadow_status` ignores closures).
* The version 1 extracts (158 provisional entries) have no recorded bounds; they remain provisional forever. Their predictions can be recomputed, but their availability bound can be checked only by re-deriving from the snapshot.
* The automation proposal has not been run anywhere. Everything about systemd, clocks, notifications and power loss can be proven only on the home server (its section 12).

## 6. Nothing was changed that you asked me to preserve

B0 is the only official baseline and is unchanged. F1 (`B0+F1_score_ridge`) is shadow-only and unchanged. The market stays a benchmark only. No model was refit, tuned or scored. No new dependency. `main` is untouched. `official_enabled` is `false`.

## 7. Addendum of 2026-12-14: owner follow-up

### 7.1 Held windows are not missed windows (D15)

You decided not to run `close-windows` for Thursday's game or any upcoming game, to keep the provisional entries and ledgers unchanged, and to begin recording missed windows only after the automation is reviewed and tested, issuance is enabled and the live rollout has started, for games the system was actually expected to issue. Done in documentation only:

* `docs/PHASE3_PLAN.md`: decision row **D15**, D13 scope amended, section 5 sentence, and a new section 9.2 subsection **"Held windows versus missed production windows"** with a side-by-side table (meaning, failure or not, ledger record, audit severity, alert, miss statistics).
* `docs/PHASE3_AUTOMATION.md`: new section 0 with the same distinction; a terminal runner state `HELD` (nothing written, quiet) separate from `ABANDONED` then `CLOSED`; alerts, stages, tests and non-goals revised so a hold is never turned into a miss.
* **No real closure was written. `experiments/ledger/primary.jsonl` and `shadow.jsonl` are byte-identical to the pushed commit (`git status` clean).** `official_enabled` is `false`.

### 7.2 The G2c code does not yet match D15 (needs your approval to change)

Observed today (2026-12-14 17:59Z, read-only): `predict audit --current-snapshot snap-ec4fab2fb7936adb` reports **0 errors and 2 warnings**, one per role: "14 game(s) kicked off with no official entry and no recorded window closure (run `nflpred predict close-windows`)". Those 14 week-14 games are **held windows**; the warning is not a finding, and its advice must not be followed. Three more points where the built code and D15 disagree:

1. `close-windows` would write a closure with reason `official_issuance_held`, recording a held window as a miss.
2. There is no rollout marker, so enabling issuance later would turn every earlier held game into an apparent miss unless closures are refused for games before the rollout start.
3. There is no notion of an armed slate, which the supervised rollout needs.

Proposed changes (not made): refuse closures while issuance is held and report such games as "held (not recorded)"; make the audit say "held window (intentional)" at information level and stop suggesting `close-windows`; add a hash-chained rollout marker (the first expected final cutoff, committed by you with `official_enabled = true`, written into each ledger by the first real run) and refuse closures before it; add an armed-slates list for the supervised rollout; drop `official_issuance_held` from the values a new closure can carry; test every case with negative controls. Details: `docs/PHASE3_PLAN.md` section 9.2.

### 7.3 D14 decisions recorded

Notifications **ntfy + email**; external hosted **dead-man's switch**; **systemd timer under a dedicated account**; **push-only live branch plus nightly off-machine backup**; initial **timing values accepted subject to fault-injection testing**; **no scheduled provisional refresh** initially; **two-week stages**; **manual supervision** during the initial rollout, no unattended 24/7 operation assumed. Their consequences for the design are in `docs/PHASE3_AUTOMATION.md` sections 10 and 11. Still open: the ntfy server and topic, the SMTP account, the dead-man's-switch provider, the arming mechanism, the rollout start value, and the first live slate.

### 7.4 Not done, by your instruction

No automation implemented, no official issuance enabled, no real window closure written, no S3 or joint modelling. B0 is the only official baseline, F1 is shadow-only, all reserved-window restrictions stand and `main` is untouched.

### 7.5 Environment note

Your `/plugin marketplace add` and `/plugin install` lines returned "`/plugin` isn't available in this environment" here (a cloud session), so the logo-design plugin was not installed; this has nothing to do with the project and nothing in the repository depends on it.
