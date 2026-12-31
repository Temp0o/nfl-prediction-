# Operator guide

How to run the system week to week. The picks are on a web page, `site/index.html`; the ledger and the checks are command-line tools.

**The short way (2026-12-31).** `python -m nflpred live run` does the whole weekly routine, `python -m nflpred live status` says how the last run went. GitHub runs the same command by itself
(`.github/workflows/live.yml`) once `claude/serene-gauss-rviang` is the default branch (Settings, General, Default branch). By hand on GitHub: Actions, "live", Run workflow; or push a change to
`experiments/live/run_request.txt`. Only the GitHub routine should commit `experiments/live/injuries/`: it holds the times at which injury rows were first seen, and two writers would split that record.
When a run fails, the page keeps the last good picks and says so; the red run on GitHub shows the step. `scripts/weekly.sh` below is the older, shorter form.

## What you get

| Output | Command | Recorded? | Use it for |
|---|---|---|---|
| **Web page and saved forecasts** | `scripts/weekly.sh` | Yes, in `experiments/forward/`, one new file per run, informational | The current model's picks with reasons, and an honest running record |
| **Preview** | `scripts/picks.sh` | No | Seeing the picks. Nothing about it can be cited as a track record |
| **Provisional entry** | `predict issue` | Yes, in the ledger, labelled provisional | A record of what was said, not scored as official |
| **Official entry** | `predict issue` inside a game's window, once switched on | Yes, permanently, one per game per model | The only record an accuracy claim can rest on. **Switched off today** (owner decision C1) |

The page's picks come from QB2 (B0's inputs, a rating from winning margins, and the expected quarterback). The preview and the ledger use the
frozen model B0 (team strength ratings plus schedule facts). On the 2009-2015 development seasons it picked the
winner in 65.9% of games; the market favourite picked 66.7% and always picking the home team 57.0%. Those are development numbers, not a
track record. B0 does not know about injuries, a backup quarterback or the weather; QB2 knows only about the quarterback.

## Set up once

Needs git, about 1 GB of free disk and Python 3.13. All of this is on a development branch, not yet on `main`:

```bash
git clone -b claude/serene-gauss-rviang https://github.com/Temp0o/nfl-prediction-.git && cd nfl-prediction-
```

**Use a machine that keeps its disk.** Everything under `data/` stays out of git, including `data/store`, the frozen copies of the data that
ledger entries were made from. Back that folder up once you start issuing.

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps   # the verified versions: use these
python -m nflpred data update       # downloads the free nflverse files (about 770 MB the first time)
python -m nflpred data build        # makes the tables
python -m nflpred data validate     # must end with "0 ERROR"
python -m pytest -m "not data" -q   # quick checks
```

**Stay on the locked versions.** With newer ones (pandas 3.1, numpy 2.5.5, scikit-learn 1.10) the ledger audit still passed, but 8 of the 28
legacy baseline results no longer reproduced exactly (not B0), and rebuilt tables differed in the last digit. scikit-learn 1.10 also warns
that the setting B0 is fitted with will be removed in 1.14. If you do change versions, run `python -m nflpred data build --full` once.

On a fresh clone, with a fast connection, the three data steps took under 3 minutes. The models already registered for 2026 are in
`experiments/models/`, so there is nothing to train.

## Every week: the web page

```bash
scripts/weekly.sh                        # refresh, rebuild, validate, save the next week's forecasts, save the betting lines apart, rebuild the page
python -m nflpred ui serve               # http://127.0.0.1:8000, on this computer only (or just open site/index.html)
git add experiments/forward site && git commit -m "Forecasts for week N" && git push     # before the first kickoff: the push time is the proof
```

- Run it **between the Monday and Thursday games**, and again **on the morning of the games**, when the injury reports are final. A game's record is the last
  file saved before its kickoff. Files are never overwritten.
- If validation reports an error, the script stops and saves nothing. After a skipped week, see "Rebuilding the data folder" below.
- A game marked "quarterback unclear" means the depth chart and the last game name different starters. Open it: both cases are shown.
- **Nothing is retrained during a season.** Once a year, when the Super Bowl is in the data: `python -m nflpred ui fit --season 2027`. It refuses to
  run early and never replaces a saved model.
- To change the page itself, edit `nflpred/ui/template.html` and run `python -m nflpred ui build`.

## The baseline's picks in the terminal

```bash
scripts/picks.sh                 # refresh, rebuild, validate, show the next week's picks
scripts/picks.sh --week 17       # a particular week
scripts/picks.sh --all           # every game still to be played
scripts/picks.sh --json          # for another program
```

`python -m nflpred predict preview` shows the same table from the data already on disk, without downloading.

Read the notes beside a game:

| Note | Meaning |
|---|---|
| projection | A team plays again before this game, so its rating is not final |
| STALE / missing results | A finished game has no result in your data: refresh before trusting the pick |
| neutral site, own stadium | Listed as neutral although one team plays there; home advantage is not counted |
| last result not yet available under the 36-hour rule | A team's previous game ended too recently to be counted |
| CHECK: kickoff time or venue looks wrong | The source schedule looks wrong. Check the real kickoff before relying on the pick |
| CHECK: kickoff looks listed too late | A game abroad listed in the US evening. It can never be official |

**Run it at least once a week, between the Monday game and the Thursday game.** If a team plays twice between two refreshes, the data
check `prior_results_available_before_final_cutoff` fails and stays failed, and no snapshot (so no ledger entry) can be made. The preview
still works and says so. This is a known limitation awaiting an owner decision (`docs/OWNER_DECISIONS.md`, item F1); the way out is under
"When something goes wrong".

## Every week: the ledger record (optional while official issuance is off)

```bash
python -m nflpred data update && python -m nflpred data update   # twice: see below
python -m nflpred data build && python -m nflpred data validate
python -m nflpred predict window-snapshot                      # prints a snapshot id
python -m nflpred predict eligibility --snapshot <id>          # read-only: what would be official, and why not
python -m nflpred predict issue --snapshot <id> --dry-run      # writes nothing
python -m nflpred predict issue --snapshot <id>                # writes the entries
python -m nflpred predict audit                                # must end with "0 error(s)"
git add experiments/ledger experiments/snapshots experiments/serving && git commit -m "Ledger: week N" && git push
```

**Run `data update` twice before a snapshot.** A snapshot's "data horizon" is the time the first source was checked, and a result downloaded
later in the same run is stamped after it, so `issue` would predict without last week's games while `preview` uses them. The second run
checks every source again, after those results arrived.

The commit matters: the audit can only detect deleted ledger lines by comparing with a committed copy. `issue` refuses to run when code
files have uncommitted changes. `predict show` prints the recorded predictions; `predict rules` prints every condition for official status.

## Official issuance (only after the owner decides C1)

Nothing below has been run. Official entries are permanent, so rehearse first with `predict eligibility --snapshot <id> --simulate-window`.

1. Set `official_enabled = true` in `config/serving.toml`, commit it, then run `python -m nflpred predict start-rollout` once.
2. Before each slate's first window: `python -m nflpred predict arm-slate --snapshot <id> --week N --slate <weekday>`, once for each weekday that has games
   (`sunday`, `monday`, `thursday`, and also `friday`, `saturday` or `wednesday` around holidays and late in the season).
3. Keep an earlier snapshot of the same week (the weekly run above): the schedule must have been recorded before the window opened.
4. In each game's window, the 90 minutes before kickoff: `data update` twice, `data build`, `data validate`, `predict window-snapshot`,
   `predict issue --snapshot <id> --scope next`, `predict audit`, commit and push. The data steps took about 3 minutes on a fresh download.
5. After the games: `predict close-windows --snapshot <id>` records any expected window that was missed. A missed entry is never filled in.

A game on a weekday you did not arm cannot be official. Unattended automation is designed (`docs/PHASE3_AUTOMATION.md`) and not built.

## Each new season

Do this at least two days after the Super Bowl (its result counts 36 hours after the game), and not before: the previous season's model stays
in use for its playoffs.

```bash
python -m nflpred data update && python -m nflpred data update
python -m nflpred data build && python -m nflpred data validate
python -m nflpred predict window-snapshot
python -m nflpred phase3 fit-live --snapshot <id> --target-season 2027                              # prints the model id
python -m nflpred phase3 fit-live --snapshot <id> --target-season 2027 --model B0+F1_score_ridge    # the shadow model
git add experiments && git commit -m "Models for 2027"
python -m nflpred predict register --role primary --model <B0 id>
python -m nflpred predict register --role shadow --model <shadow id>
git add experiments/ledger && git commit -m "Register 2027 models" && git push
```

A model can be registered once per season and is fixed for that season. A model left over from last season can never write an official
entry, and `preview` refuses to use it for the new season.

## When something goes wrong

| What you see | What to do |
|---|---|
| `validate` reports `prior_results_available_before_final_cutoff` | A refresh was skipped. Rebuild the data folder from a new download (below) |
| `validate` reports any other ERROR | Read the line. Do not issue, and keep the report folder it names |
| `preview` says the model is fitted to serve another season | Do "Each new season" |
| `preview` or `issue` says no model is registered | Register one (last block above) |
| `issue` says the working tree has uncommitted code changes | Commit or undo the code change first |
| `audit` reports an error | Stop issuing. Do not edit ledger files by hand; restore them from git and investigate |
| "no space left" | `python -m nflpred data prune-superseded --keep 2` (dry run; add `--yes` to delete old raw copies) |

### Rebuilding the data folder after a skipped refresh

```bash
mv data/v1 data/v1.before-rebuild      # keep it: it holds the times things were first seen. Leave data/store where it is
python -m nflpred data update
mkdir -p data/v1/raw/_first_seen        # carry the injury capture times over: they cannot be downloaded again
cp data/v1.before-rebuild/raw/_first_seen/injury_rows.jsonl data/v1/raw/_first_seen/ 2>/dev/null || echo "no injury capture times to carry over"
python -m nflpred data build && python -m nflpred data validate
```

This was tested: it clears the error. The cost: in the new folder the past results carry the standard rule time (game end plus 36 hours)
instead of the time you first saw them. It is a workaround, not a fix.
