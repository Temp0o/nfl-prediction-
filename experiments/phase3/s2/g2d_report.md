# G2d report: D15 implemented (held windows are not missed windows)

Written 2026-12-14 for owner review. **Nothing was activated.** `official_enabled = false` (`config/serving.toml` line 12), no rollout date is set, `start-rollout`, `arm-slate` and a real `close-windows` were **never run against `experiments/ledger`**, the unattended runner is not implemented, S3 has not begun. Both ledgers are byte-identical to before this change.

| Ledger | sha256 (unchanged) |
|---|---|
| `experiments/ledger/primary.jsonl` | `2f273e2295eb26146b41fb2be663eba1a45c154cdf05065a658d96e8de21b8e4` (80 lines: 1 registration, 79 provisional, 0 official, 0 markers, 0 armings, 0 closures) |
| `experiments/ledger/shadow.jsonl` | `1ba23c22a6bcf42a9140033d343a6826c2a2f08b7471c36ed636843510e3e9dc` (same shape) |

## 1. What was asked and where it is

| # | Owner requirement (2026-12-14) | Implemented in | Proved by |
|---|---|---|---|
| 1 | Refuse close-windows while official issuance is held | `ledger.py::Ledger.close_window`, `windows.py::close_due`, `cli_predict.py::cmd_close_windows`; rule W8 | `test_phase3_rollout.py` section 1 (dry run and real run identical; file bytes unchanged) |
| 2 | Audit identifies intentional held windows as held, not missed | `audit.py::audit_windows`; rule A3 | held windows are `info` only: "N held window(s), intentional and never recorded as missed (reason)"; `test_the_audit_reports_a_held_window_as_information_and_never_as_a_warning_or_an_error` |
| 3 | Hash-chained rollout marker that establishes when official issuance became active | `rollout.py`, `ledger.py::Ledger.start_rollout`, `nflpred predict start-rollout`; rules W10, A2 | marker tests (real clock only, written once, names config sha256 and commit, git-verified by the audit) |
| 4 | Historical held windows never become missed after rollout begins | `rollout.classify`: a window whose final cutoff is at or before `activated_at` is `held:before_rollout` for ever | `test_a_game_that_kicked_off_before_the_rollout_stays_held_after_issuance_is_enabled`, `test_a_forged_closure_of_a_historical_held_window_is_an_audit_error_even_with_a_valid_chain`, arming and closing refused |
| 5 | Only explicitly armed slates are expected; unarmed slates generate no records or alerts | `slate_armed` entries, `ledger.py::Ledger.arm_slate`, `nflpred predict arm-slate`; rule W11 | `test_an_unarmed_window_is_held_and_creates_no_record_no_warning_and_no_error`, arming/disarming tests |
| 6 | Tests for held windows, rollout activation, armed and unarmed slates, forged markers, attempts to close historical held windows | `tests/test_phase3_rollout.py` (new, 48 tests), `tests/test_phase3_windows.py` (rewritten, 23), updated ledger and issue tests | section 4 |

Sunday slate preferred for the first rollout: recorded in `docs/PHASE3_AUTOMATION.md` (sections 0 and 11) as a **preference only**; no date, no arming, no marker.

## 2. The model in one paragraph

A game's window [final cutoff, kickoff) is either **held** (intentional; never recorded as a miss; no alert) or **expected** (a recordable miss). The classification is one pure function, `rollout.classify(entries, game_id, kickoff, cutoff)`, of the ledger's own hash-chained entries and the real clock. It never reads today's `official_enabled` value or any editable file, so flipping the flag or auditing years later cannot reclassify history. Reasons: `held:rollout_not_started` (no valid marker), `held:before_rollout` (cutoff at or before the marker's `activated_at`), `held:not_armed` (no arming for that exact game and kickoff recorded before its cutoff, or later disarmed), otherwise `expected`. Official issuance is itself refused for a window that is not expected (fail closed), and `close_window` is refused unless the window is expected, kickoff has passed and no official entry exists.

New entry kinds in the same per-role chain (neither is a prediction, neither affects any count):

* `rollout_started`: once per ledger; `activated_at` (real clock), `mode = supervised`, `official_enabled = true`, `serving_config_sha256`, `code_commit`, `started_by`. `start-rollout` refuses while `official_enabled` is false, with a dirty working tree, or with no registered model.
* `slate_armed`: `arm` or `disarm`, explicit games with exact kickoffs and final cutoffs, `earliest_cutoff_utc`, `recorded_at`. Allowed only after the marker and strictly before the slate's earliest final cutoff; whole-slate only; idempotent.
* `window_closed` (existing): now only for expected windows, reason always `no_official_entry_issued`, plus `expected_window {rollout_seq, armed_seq}`.

## 3. Audit output on the real ledgers (read-only, current snapshot `snap-ec4fab2fb7936adb`)

```
INFO  primary: 80 entries, hash chain intact
INFO  primary: git: 303230 committed bytes are an exact prefix
INFO  primary: 79 predictions (0 official, 79 provisional), 1 registrations
INFO  primary: 14 held window(s), intentional and never recorded as missed (official issuance has not been activated in this ledger (no rollout_started entry)): 2026_14_ATL_CLE, ...
INFO  primary: rollout: official issuance has never been activated in this ledger (no rollout marker)
INFO  primary: 0 expected window(s) recorded as missed
INFO  primary: 79 entries carry a version 1 input extract (written before decision D12): provisional only, no availability bounds recorded
INFO  shadow: (the same seven lines for the shadow ledger; 358761 committed bytes are an exact prefix)
audit: 0 error(s), 0 warning(s)
```

Before D15 the 14 week-14 games that have already kicked off (Thursday and the Sunday games) were reported as warnings telling the operator to run `close-windows`. They are now information, and Monday's PIT@JAX (kickoff 2026-12-15T01:15Z) will be reported the same way when it kicks off. `python -m nflpred predict close-windows --snapshot snap-ec4fab2fb7936adb --dry-run`:

```
official issuance HELD (D10): nothing is recorded, every passed window is a HELD window, not a missed one  [dry run: nothing is written]
[primary] would record 0 missed expected window(s); already recorded 0; has an official entry 0; HELD (not recorded) 14; refused 0
[shadow]  would record 0 missed expected window(s); already recorded 0; has an official entry 0; HELD (not recorded) 14; refused 0
```

(The full output lists each held game with the reason "official issuance is held (official_enabled = false)".)

## 4. Tests

See section 6 of this report for the final totals of the full-suite run. Focused results at the time of writing:

* `tests/test_phase3_rollout.py` 48 passed (held windows refused while held; flag flips never reclassify; marker rules, idempotence, no time parameter; official entries need marker and arming; historical held windows cannot be closed, armed or forge-closed; armed and unarmed slates; arming before the cutoff only; disarm; whole-slate idempotent arming; flexed kickoff must be re-armed; forged markers and arming entries each with a control; second marker; backdating; late or pre-marker arming ignored; official entry in a held window is an audit error; closure references; chain and git-prefix tail deletion; marker versus git; cross-ledger agreement; `audit_role` with the new kinds; the pause scenario in section 5).
* `tests/test_phase3_windows.py` 23 passed (rewritten for the expected-window model; tampering, ordering, counts, `close_due` with held and expected windows).
* `tests/test_phase3_ledger.py` 15, `tests/test_phase3_issue.py` 13, `tests/test_phase3_rules.py`, `tests/test_phase3_official_gate.py`, `tests/test_phase3_architecture.py` pass. The rules table (`g2d_rules.txt`, regenerated with `python -m nflpred predict rules`) now has write rules W1-W11 and audit rules A1-A3; the rules tests check every enforcement point and proving test named exists.

## 5. Remaining risks and limits (please review)

1. **A pause after arming does not un-expect a slate.** The expectation is a hash-chained ledger entry. If official issuance is switched off after a slate was armed and switched back on after that slate kicked off, the armed windows are still expected and a closure becomes legal (a real miss: the slate was promised and not delivered). The remedy is `arm-slate --disarm`, allowed only before the slate's earliest final cutoff. No `rollout_halted` entry was built. Pinned by `test_a_slate_armed_before_a_pause_stays_expected_after_it_and_disarming_is_the_only_remedy`. Decision for the owner: accept this, or add a halt entry.
2. **A forger who recomputes every hash cannot be detected from the file alone.** Someone with write access who rewrites the chain end to end and keeps timestamps internally consistent can fabricate a marker or an arming. What catches it: the committed-prefix check against git, the audit's marker check against the committed `config/serving.toml` at the named commit, and (D14, not built) off-machine chain-head anchors. This is the same limit the ledger had before D15.
3. **Stricter than the minimum asked: official entries need an armed game.** Requirement 5 was written for closures; I applied the same expectation to issuance (an official entry is refused for an unarmed game), so that an official entry can never exist where the audit would call the window held. Consequence: `issue` reports unarmed games as held. If you wanted unarmed games to remain issuable, say so.
4. **Supervised mode only.** Marker mode other than `supervised` is rejected. Leaving supervised mode (every game after the rollout expected) is not implemented and needs its own decision.
5. **Arming is keyed by (game_id, kickoff).** A game whose kickoff is flexed is not expected until it is armed again for the new kickoff (arming must still precede the new cutoff); otherwise its window is held.
6. **Marker git verification needs a git checkout.** In a non-git directory the audit warns (cannot verify); a named commit that does not exist is an error.
7. **Role consistency** is enforced by the audit (`audit_cross`: marker present in one role only, or different armed sets, is an error) but not at write time: `start-rollout` and `arm-slate` write each role under its own lock in sequence, so a crash between them leaves one role ahead until the command is re-run (both are idempotent, and `issue` would hold the lagging role).
8. **Never exercised for real.** Every write path was tested only on temporary ledgers with an injected clock. The first real `start-rollout` is an irreversible append to both ledgers; run `--dry-run` first.

## 6. Verification

* **Full suite** (`python -m pytest -q -p no:cacheprovider`, real-data tests included): **704 collected, 704 passed, 0 failed, 0 skipped** (G2c: 657; net +47 = 48 new rollout tests, minus one windows test merged during the rewrite, 24 to 23). Per-file counts are in section 4.
* **Baseline** `python -m nflpred baseline verify`: **28/28 configurations reproduce the original results** (bitwise, max|diff| 0).
* **Frozen files**: `git diff b6392f4 -- src nflpred/baseline_v0.py tests/golden config/default.toml config/phase2.toml` is empty; `nflpred/data` differs from `4388a70` only in `download.py` and `settings.py` (D9-B, unchanged); `config/serving.toml` is untouched (`official_enabled = false`); `origin/main` is still `4388a7057485d5b9b772766851e278183c613b70`.
* **Ledgers**: both sha256 values at the top of this report were re-checked after the audit and the dry run; they are unchanged.
* **Files changed**: `nflpred/serving/rollout.py` (new), `ledger.py`, `windows.py`, `audit.py`, `issue.py`, `rules.py`, `nflpred/cli_predict.py`; tests `test_phase3_rollout.py` (new), `test_phase3_windows.py`, `test_phase3_ledger.py`, `test_phase3_issue.py`; docs `PHASE3_PLAN.md`, `PHASE3_AUTOMATION.md`, `ARCHITECTURE.md`; this report and `g2d_rules.txt`.
