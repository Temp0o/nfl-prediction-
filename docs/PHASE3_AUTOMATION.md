# Phase 3: automating refresh and issuance on the home server (proposal D14)

**Status: proposal for owner review. Nothing in this document is implemented, scheduled or running. No unattended issuer exists.
`official_enabled = false` in `config/serving.toml` stays until the automated process has been reviewed and tested (D10, D14).**

Written 2026-12-11 for review. Everything the proposal relies on already exists as a manual, tested command (section 2); what is new is only *who runs it, when, and what happens when it fails*.

## 1. Principles

1. **The runner adds execution, never authority.** What may become official is decided in exactly two places that the runner cannot change: the status rules (`decide_status`, rules O1-O13) and the ledger's write rules (W1-W8). The switch that allows official entries (`official_enabled`) is a committed owner decision. The runner reads it; it has no code path that edits it, and the runner's account has no write access to `config/`.
2. **Fail closed.** Any doubt (clock, data, validation, code version, audit, disk, lock) means: do not issue. An un-issued window costs one game's official entry; a wrong official entry spoils the evidence. A missed window is recorded (D13), never repaired.
3. **Silence is a failure.** Notifications can fail too, so a missing "all is well" signal (a heartbeat the server cannot fake from a dead machine) is itself an alert.
4. **Every step is idempotent and restartable.** A crash, reboot or double start repeats work harmlessly: the ledger de-duplicates by (game, snapshot, as-of, model), closures are idempotent, snapshots are content-addressed plus stamped.
5. **No new Python dependencies** (pandas, numpy, scikit-learn only). Scheduling is the operating system's job (systemd); HTTP notifications use the standard library.
6. **One source of truth for time.** The ledger writes the real system clock; the runner's decisions use the same clock, and it refuses to act when that clock is not demonstrably synchronised.

## 2. What exists today (the manual sequence the runner will repeat)

Measured on real data in G2b (`experiments/phase3/s2/window_timing_g2b.log`):

| Step | Command | Typical time | Success means |
|---|---|---|---|
| 1 refresh | `python -m nflpred data update --through <season>` | 7-8 s | exit 0; every source verified (download, same-content or strong-ETag unchanged); `_source_checks.jsonl` grew |
| 2 build | `python -m nflpred data build` | 2 s (only changed tables rebuilt) | exit 0 |
| 3 validate | `python -m nflpred data validate` | 64 s | exit 0, **0 ERROR** (warnings are reported, not blocking) |
| 4 snapshot | `python -m nflpred predict window-snapshot` | 2-4 s | a new snapshot completed after step 3 |
| 5 issue | `python -m nflpred predict issue --snapshot <id>` | about 5 s | exit 0; both roles; per-game outcomes reported |
| 6 close | `python -m nflpred predict close-windows --snapshot <id>` | under 1 s | every game past kickoff with no official entry recorded (D13) |
| 7 audit | `python -m nflpred predict audit --current-snapshot <id>` | a few seconds | 0 errors |

A cycle is about 90 s against a 90-minute window (a 60-fold margin). Compute is not the constraint; **correct ordering, correct time and not silently failing** are.

Two facts that shape the design:
* **The features do not depend on when inside the window the cycle runs.** An official entry is built as of the game's final cutoff and data fetched later cannot reach it (P5, tested to 1e-12). So the runner does not need to race the cutoff: it can start a couple of minutes after it and keep about 80 minutes of retries.
* **One `issue` run already handles every open game.** For each game whose final cutoff has passed it builds the official-eligible entry; for the others it builds provisional entries. That is wasteful (each cycle would append ~80 entries per role, about 4 MB of ledger a week) and mixes concerns. The proposal adds a narrow scope, `--scope window`: *only games whose window is open right now* (cutoff passed, not kicked off). It is a small change to `issue.py` with its own tests, made at implementation time, not now.

## 3. Architecture

```
                    systemd timer (every minute)         external dead-man's switch
                              │                                    ▲ ping each tick
                              ▼                                    │
 ┌──────────────────────────────────────────────────────────────────────────────────────┐
 │  nflpred automate tick   (stateless, idempotent; flock so only one tick runs)       │
 │   1. HALT file present?  → notify, stop                                              │
 │   2. preflight (clock, disk, code pin, config, ledger audit, network)                │
 │   3. plan: read the freshest validated schedule → slots (one per distinct cutoff)   │
 │   4. for each slot: look at persisted state + real clock → do the next step or wait │
 │   5. after any kickoff: close-windows, audit                                         │
 │   6. persist events; notify on transitions; ping heartbeat                           │
 └──────────────────────────────────────────────────────────────────────────────────────┘
        │ calls the existing commands as subprocesses, in order, with timeouts
        ▼
   data update → data build → data validate → predict window-snapshot → predict issue → audit → (git commit + push of ledger files)
```

Why a **per-minute stateless tick** and not a long-running daemon or a timer per game:
* A missed timer, a reboot, a laptop-style suspend or a crashed process all resolve themselves at the next tick, which re-derives what is due from persisted state and the clock.
* There is no in-memory schedule to go stale when the NFL moves a game (flex scheduling). The plan is recomputed from the freshest schedule each tick.
* If the tick stops running, nothing happens (fail closed), and the heartbeat stops (alert).

Components (all new code under `nflpred/automation/`, none touching Phase 1, B0, F1 or the gate):

| Component | Job |
|---|---|
| `planner` | From a validated schedule, list the slots for the next 8 days: slot id, cutoff, kickoff list, `start_at = cutoff + 2 min`, `stop_starting_at = earliest kickoff - 8 min`, `hard_stop = earliest kickoff - 3 min`. Read-only. |
| `preflight` | The checks in section 6 that must hold before any step; each failure is a named, logged, notified reason. |
| `steps` | Thin wrappers that run one existing command with a timeout and capture exit code, duration and output tail into the event log. No logic about what is official. |
| `state` | Append-only JSON-lines event log per slot (`automation/state/<slot>.jsonl`) and a current-state file; atomic writes. |
| `notify` | Sends events to the owner's channels and the heartbeat; standard library only; never blocks a step. |
| `tick` | The loop body above. |

## 4. Per-game cutoff handling

* **Slots.** Games with the same final cutoff share a slot (the nine 18:00Z Sunday games share 16:30Z). On 2026-12-13 there are four Sunday slots (16:30Z, 19:35Z, 19:55Z, 23:50Z), Thursday has one, Monday has one. The 19:35 and 19:55 slots are 20 minutes apart: with a 90 s cycle they run back to back, and the second one also catches up anything the first could not issue (the window-open scope means a game is never skipped just because its own slot's cycle failed).
* **Per slot, the cycle** is: sweep (update, build, validate) *after* the cutoff, window snapshot, issue (window scope), close-windows if a kickoff has passed, audit, durable commit. It starts at `start_at` and may be repeated every 4 minutes while `now < stop_starting_at`, because a cycle needs about 90 s and a safety margin; a cycle that cannot finish before `hard_stop` is not started.
* **Success of a slot** = for every game of the slot and both roles, an official entry is in the ledger (when enabled) or the game is reported held (while `official_enabled = false`), the audit has 0 errors, and the post-issue verification (section 5) passed.
* **A slot that does not succeed by `hard_stop` is abandoned**: critical notification, then at kickoff `close-windows` records the missed window. Nothing is retried after kickoff and nothing is ever filled in.
* **Flex scheduling.** The plan is recomputed from the freshest schedule every tick. If a kickoff moves, its slot moves with it. A game flexed to a time that makes its window shorter than a cycle is simply abandoned; a change inside the last 90 minutes cannot be witnessed by an earlier snapshot (P5), so it would be provisional by the rule anyway.
* **No waiting inside the window for "better data".** The as-of is the cutoff; later data cannot enter. The cycle runs once successfully and is done.

## 5. State machine and verification

```
PLANNED ──now ≥ start_at──▶ PREFLIGHT ──ok──▶ SWEEP ──▶ BUILD ──▶ VALIDATE ──▶ SNAPSHOT ──▶ ISSUE ──▶ VERIFY ──▶ DONE
   │                            │fail            │fail      │fail      │ERROR>0     │fail       │fail      │fail
   │                            ▼                ▼          ▼          ▼            ▼           ▼          ▼
   │                         RETRY_WAIT (next try in 4 min while now < stop_starting_at)  ◀───────────────────
   └──now ≥ hard_stop with no DONE──▶ ABANDONED ──kickoff passed──▶ CLOSED (window_closed recorded)
```

**VERIFY** (after issue, before DONE), all of which must hold:
1. the snapshot used completed **after the slot's cutoff** and **before** `issued_at` (read from the manifest, not from the runner's own notes);
2. the horizon file is version 2 with basis `all_sources_verified` and `data_horizon >= cutoff`;
3. for every game of the slot and each role the ledger holds exactly the expected entry (official when enabled and eligible; otherwise reported held with the reason);
4. `predict audit --current-snapshot` has 0 errors;
5. the ledger files' new tail hash equals what the issue step reported.
A failed VERIFY after a successful write does not retry the write; it raises a critical alert (an entry exists that did not verify) and **halts further issuance** (writes the HALT file) until the owner clears it.

## 6. Fail-closed behaviour

| Condition | Behaviour | Alert |
|---|---|---|
| HALT file present (owner or runner created) | no step runs; heartbeat continues with status `halted` | critical, repeated every 6 h |
| System clock not synchronised (`timedatectl`/chrony says unsynchronised, or offset above 250 ms against chrony's own estimate), or the clock moved backwards or by more than 2 s between ticks | no step; no issuance | critical |
| Code not at the **approved commit**, working tree dirty, or `config/` differs from the approved hashes | no step | critical |
| `official_enabled` differs from the value recorded at approval (e.g. flipped by a stray edit) | no issuance; sweep and verification only | critical |
| Another tick or a manual run holds the lock | this tick exits | none (heartbeat shows `busy`); critical if busy for more than 20 minutes |
| Disk below 5 GB free, data directory unwritable, ledger directory unwritable | no step | critical |
| Network unreachable or a source host failing | sweep fails; retry while time remains; horizon cannot advance, so entries would be provisional anyway | warn on first failure, critical on abandon |
| `data update` result `error` or `absent` for any source | no confirmation is written for it, so the horizon cannot reach the cutoff; the cycle is treated as failed and retried | warn |
| `data validate` reports any ERROR | no snapshot, no issue; retry (the source may be fixed on the next sweep) | warn, critical on abandon |
| Snapshot not created after the cutoff, or created before the sweep ended | no issue | critical |
| Ledger audit has any error before issuing | no issuance; HALT file written | critical |
| Ledger last line incomplete, chain broken, or committed prefix diverged | all writes refused by the ledger itself; HALT | critical |
| Model registration or artifact hash mismatch | refuse (the ledger already does) | critical |
| Any unexpected exception or step timeout | state FAILED_STEP, retry per policy; never skips ahead to a later step | warn, critical on abandon |
| Process killed in the middle of an `issue` run | the next tick re-runs it; entries already written are not duplicated; a torn last line makes the ledger refuse to append (HALT) rather than guess | critical if torn |
| Kickoff reached with no official entry | `close-windows` records the missed window | critical if issuance was enabled, info if held |

The runner **never** edits `config/serving.toml`, never writes a ledger line itself (only the `predict` commands do, through the ledger class), never passes a clock or time to any command (none accepts one), and never disables a check to get green.

## 7. Notifications

Events and severities (each message carries slot id, game list, outcome, the ledger head hash per role, and the audit result; never credentials, never personal data):

| Event | Severity |
|---|---|
| Slot DONE (counts: eligible, written, held, withheld) | info |
| Retry scheduled, or a source temporarily unreachable | warn |
| Slot ABANDONED, window closed unrecorded or recorded as missed (when enabled) | critical |
| Audit error, ledger anomaly, clock/commit/config preflight failure, HALT written | critical |
| Daily summary (next slots, last 24 h outcomes, disk, clock offset) | info |
| Ledger push to the remote failed | warn, critical after 3 consecutive |

Channels must be chosen by the owner (section 11). The design needs two kinds:
* a **push channel** for events (self-hosted or hosted ntfy, Telegram bot or email through SMTP; all reachable with `urllib`/`smtplib`);
* a **dead-man's switch**: the runner pings an external heartbeat URL on every tick; the external service alerts the owner if pings stop for 5 minutes. This is the only thing that notices the home server itself being down, offline, unplugged or hung. Without it, "no news" is ambiguous.

Notification failures never block or change a step; they are retried and logged, and the daily summary reports the count of undelivered alerts.

## 8. Durability and tamper evidence on the server

The audit detects deletion of the last ledger lines only against a committed copy, and a home server can lose its disk. So after each verified slot:
1. commit `experiments/ledger/*.jsonl`, the new snapshot manifests and horizon files to a **dedicated live branch** (`live/ledger`, never `main`, never the development branch), signed with the server's key, and push to the remote with a deploy key that can push **only that branch**;
2. include each role's chain head hash in the notification, so an independent timestamped copy of the head exists outside the server (a tamper would have to rewrite the owner's inbox or phone as well);
3. nightly, copy the ledger directory to a second place (NAS or object storage) with immutable retention if available.
A failed push does not stop the next slot (the ledger is the source of truth) but escalates after three failures.

## 9. Authority and access control

* A dedicated unprivileged account runs the timer. It may write only `data/`, `experiments/ledger/`, `experiments/snapshots/`, `experiments/serving/horizons/`, the automation state directory and logs; it cannot write code, `config/`, the approved-commit file or the HALT-clearing path.
* The **approved commit** lives in a root-owned file outside the repo (`/etc/nflpred/approved_commit`). The owner updates it after reviewing a change. The runner refuses to act at any other commit. This stops an unreviewed code change from ever touching official issuance, and it ties each ledger entry's `code_commit` to something that was reviewed.
* **Kill switch:** `touch /etc/nflpred/HALT` stops everything on the next tick; removing it requires the owner. The runner can create a HALT but cannot remove one.
* The runner's outbound access is limited to the data sources, the notification endpoint, the heartbeat URL and the git remote.
* Secrets (deploy key, notification token) sit in root-owned files readable only by the runner's account, outside the repository, never printed in logs or notifications.

## 10. Rollout and acceptance criteria

Each stage needs the owner's explicit go before the next; `official_enabled` is changed only by the owner in the last stage.

| Stage | What runs | Exit criteria |
|---|---|---|
| 0. Rehearsal here | Simulated weeks with a fake clock and fault injection in the test suite (section 12); no real server | All drills pass; owner reviews the code and drill results |
| 1. Shadow of the process | On the server: planner, preflight, notifications and heartbeat only. Nothing is swept or issued | 2 weeks, every slot planned correctly (checked against the real schedule), heartbeat and alert drills delivered to the owner's devices |
| 2. Dry cycles | Full cycle through `issue --dry-run` and `close-windows --dry-run`; `official_enabled = false` | 2 consecutive game weeks (Thursday to Monday), every slot DONE or correctly ABANDONED, audit 0 errors, no manual intervention |
| 3. Provisional live | Real writes of provisional entries and real `close-windows` records; `official_enabled = false` | 2 consecutive game weeks, 100% of windows either closed-and-recorded or held, 0 unrecorded windows, ledgers pushed, drills repeated on the server (power pull, network cut, clock step) |
| 4. Owner decision | Owner reviews the stage 3 evidence and the code at the approved commit | Owner commits `official_enabled = true` at a chosen commit and starts with one slate, watched |

## 11. Decisions I need from the owner

| # | Decision | My recommendation |
|---|---|---|
| 1 | Notification channel(s) | A self-hosted or hosted **ntfy** topic for events plus **email** as a second channel; both reachable from the standard library |
| 2 | Heartbeat service | A hosted dead-man's switch (e.g. healthchecks.io) because it must not depend on the home server or home network; or a second always-on machine |
| 3 | Form of deployment | systemd timer + service under a dedicated account (no container), repository checkout owned by root and writable only in the data directories |
| 4 | Ledger durability | `live/ledger` branch with a push-only deploy key, plus a nightly copy off the machine |
| 5 | Timing parameters | start at cutoff + 2 min; retry every 4 min; stop starting new cycles 8 min before the earliest kickoff of the slot; hard stop 3 min before |
| 6 | Whether provisional entries are also refreshed on a schedule (for example once a day) | No in the first stages: window-scoped issuance only, so the ledger grows by about 1-9 entries per slot instead of about 80 |
| 7 | Rollout length | The 2-week stages above, or longer for the 2027 season start |
| 8 | Who is on call for critical alerts during game windows | The owner; if nobody is, the system stays fail-closed and records the miss |

## 12. How it will be tested (implementation stage, after approval)

Can be tested here (no real server): the runner is written so its clock and its command runner are injectable **in tests only** (the ledger still refuses a substituted clock for the repository ledger path). A simulated-week harness drives ticks across Thursday to Monday with a fake clock and fake commands, and asserts:
* official-eligible entries only inside windows; nothing after kickoff; missed windows closed and recorded; no double issue after a crash at **every** step boundary (kill and restart);
* every fail-closed row of section 6 as a fault-injection case, each with a negative control showing the same schedule succeeds when the fault is absent;
* clock jumps (NTP step forwards and backwards), DST and time-zone edges, a flexed kickoff, two slots 20 minutes apart, a tick that overlaps the next, a notification outage, a push failure, a torn ledger line;
* the runner never calls anything that writes `config/` and never passes a time argument (static check, as for the CLI today);
* the planner reproduces the 2026 week 14 slots from the real schedule snapshot (the cutoff table in the G2b report).

Only on the real server: systemd behaviour across reboot and suspend, chrony/timedatectl output, real notification delivery and heartbeat alarms, power-loss recovery, deploy-key permissions. Those are the stage 1-3 drills and cannot be signed off from here.

## 13. What this proposal deliberately does not do

* It does not enable official issuance, edit any config, or run anything unattended.
* It does not retrain, refit, tune or score anything; B0 stays the only official baseline and F1 a frozen shadow.
* It does not add a dashboard, a web service, FastAPI, Ollama or any new dependency.
* It does not backfill: a window that passes without an official entry is recorded as missed and stays missed.
