"""One unattended run: put the injury record back, refresh, build, validate, save forecasts if anything changed, save the betting lines apart, rebuild the page, write the status.

Every step runs in its own process and is timed. The first failing step stops the run: nothing after it happens, the page keeps the last good forecasts, a forecast already saved is kept, and
`site/status.json` says what failed and since when, so old information is never presented as current. Trains nothing; never touches the ledgers or an earlier file.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..config import Config
from ..data.settings import load_data_cfg
from . import state

MIN_GAP_MINUTES = 10
STEP_SECONDS = 420                                        # no single command may hang the run
RUN_SECONDS = 15 * 60                                     # after this no new command starts, so that the result can still be saved and reported


def stamp(t: datetime | None = None) -> str:
    return (t or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")


def status_path(cfg: Config) -> Path:
    return cfg.paths.root / "site" / "status.json"


def read_status(cfg: Config) -> dict:
    p = status_path(cfg)
    return json.loads(p.read_text()) if p.exists() else {}


def season_of(now: datetime) -> int:
    """The NFL season in progress: it starts in the autumn and ends with the Super Bowl in February; from March on the coming one."""
    return now.year if now.month >= 3 else now.year - 1


def too_soon(last: dict, now: datetime, minutes: int = MIN_GAP_MINUTES) -> bool:
    """A second run right after a good one adds nothing (a repeated trigger)."""
    if last.get("result") != "ok" or not last.get("finished_utc"):
        return False
    return (now - datetime.fromisoformat(last["finished_utc"].replace("Z", "+00:00"))).total_seconds() < 60 * minutes


class StepFailed(RuntimeError):
    def __init__(self, step: str, detail: str):
        super().__init__(f"{step}: {detail}")
        self.step, self.detail = step, detail


def _tail(text: str, n: int = 3) -> str:
    return " | ".join([x.strip() for x in text.strip().splitlines() if x.strip()][-n:])[:400]


def _line(ex: Exception) -> str:
    return " ".join(str(ex).split())[:140]


def shell(step: str, args: list[str], root: Path, steps: list[dict], tries: int = 1, wait: float = 30.0, until: float | None = None) -> str:
    """Run one command; record how it went; raise StepFailed after the last try. `until` (monotonic seconds) is when the whole run has to be done."""
    for i in range(tries):
        t0 = time.monotonic()
        limit = STEP_SECONDS if until is None else min(STEP_SECONDS, until - t0)
        if limit <= 0:
            steps.append({"step": step, "ok": False, "seconds": 0.0, "detail": "not started: the run had already taken too long"})
            break
        try:
            r = subprocess.run([sys.executable, *args], cwd=root, capture_output=True, text=True, env={**{k: v for k, v in os.environ.items() if k != "ODDS_API_KEY" or step == "odds"}, "PYTHONPATH": str(root)}, timeout=limit)
        except subprocess.TimeoutExpired:
            r = subprocess.CompletedProcess(args, 124, "", f"stopped after {limit:.0f} seconds without finishing")
        steps.append({"step": step, "ok": r.returncode == 0, "seconds": round(time.monotonic() - t0, 1), **({} if r.returncode == 0 else {"detail": _tail(r.stdout + "\n" + r.stderr)})})
        print(f"[{step}] {'ok' if r.returncode == 0 else 'FAILED'} in {steps[-1]['seconds']} s: {_tail(r.stdout, 1)}", flush=True)
        if r.returncode == 0:
            return r.stdout
        print(r.stdout[-3000:], r.stderr[-3000:], sep="\n", file=sys.stderr, flush=True)
        if i + 1 < tries:
            time.sleep(wait)
    raise StepFailed(step, steps[-1]["detail"])


def gather(cfg: Config, season: int, notes: list[str]):
    """The context that is shown but not fed to the model. A source that fails is named in `notes`; the run goes on."""
    from ..data.pregame import PregameData
    from ..ui import forward
    from . import extra
    dcfg = load_data_cfg(cfg)
    t = PregameData(cfg, dcfg).table("dim_team")
    team_of = dict(zip(t["team_name"], t["team"]))
    alias = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}
    found, roster, espn = [], {}, {}
    try:
        r = extra.rosters(cfg, dcfg, season, lambda x: alias.get(x, x))
        roster = r["by_player"]
        found.append({"source": "weekly_rosters", "what": "roster status", "publisher": "nflverse", "updated_utc": r["updated_utc"], "checked_utc": stamp(), "covers": f"week {r['week']}"})
    except Exception as ex:                                                    # shown context only: never stops the forecasts
        notes.append(f"roster statuses could not be read ({_line(ex)})")
    try:
        e = extra.espn(dcfg, season, team_of)
        espn = e["by_player"]
        found.append({"source": "espn_injuries", "what": "second opinion on injuries", "publisher": "ESPN, republished by sportsdataverse", "updated_utc": e["updated_utc"], "checked_utc": stamp(),
                      "covers": f"snapshot of {e['as_of']}"})
    except Exception as ex:
        notes.append(f"the second injury source could not be read ({_line(ex)})")
    return forward.Extras(roster=roster, espn=espn, sources=tuple(found))


def freshness(cfg: Config, extras) -> dict:
    """Ages of the sources as of THIS run, whether or not it saved a forecast; the page shows these."""
    import pandas as pd
    from ..data.pregame import PregameData
    from ..ui import forward
    dcfg = load_data_cfg(cfg)
    pg = PregameData(cfg, dcfg)
    games = pg.table("dim_game")
    done = games[games["is_played"].fillna(False).astype(bool)]
    return {"sources": forward.sources(dcfg, games, pg.depth_asof("final")[1]) + list(extras.sources), "last_result_utc": f"{pd.to_datetime(done['kickoff_utc'], utc=True).max():%Y-%m-%dT%H:%M:%SZ}"}


def forecast(cfg: Config, season: int, steps: list[dict], notes: list[str], extras) -> tuple[str, str | None, list[str]]:
    """('ok' | 'unchanged' | 'waiting' | 'idle', file name or None, what changed)"""
    from ..serving.preview import PreviewError
    from ..ui import forward, model_store
    t0 = time.monotonic()
    if not model_store.model_path(cfg, season).exists():
        notes.append(f"no model has been fitted for {season} yet, so there are no forecasts for it (python -m nflpred ui fit --season {season})")
        return "idle", None, []
    try:
        path = forward.capture(cfg, season, extras=extras, only_if_changed=True)
    except forward.NothingToSave as ex:
        steps.append({"step": "forecast", "ok": True, "seconds": round(time.monotonic() - t0, 1), "detail": str(ex)[:300]})
        print(f"[forecast] {ex}", flush=True)
        return ex.kind, None, []
    except PreviewError as ex:                                                 # no game left to forecast
        notes.append(_line(ex))
        steps.append({"step": "forecast", "ok": True, "seconds": round(time.monotonic() - t0, 1), "detail": str(ex)[:300]})
        print(f"[forecast] {ex}", flush=True)
        return "idle", None, []
    except Exception as ex:
        steps.append({"step": "forecast", "ok": False, "seconds": round(time.monotonic() - t0, 1), "detail": f"{type(ex).__name__}: {str(ex)[:300]}"})
        raise StepFailed("forecast", steps[-1]["detail"]) from ex
    steps.append({"step": "forecast", "ok": True, "seconds": round(time.monotonic() - t0, 1), "detail": path.name})
    print(f"[forecast] saved {path}", flush=True)
    return "ok", path.name, json.loads(path.read_text())["changes"]


def run(cfg: Config, *, force: bool = False, trigger: str = "manual", season: int | None = None) -> dict:
    now = datetime.now(timezone.utc)
    root, dcfg, before = cfg.paths.root, load_data_cfg(cfg), read_status(cfg)
    if not force and too_soon(before, now):
        print(f"skipped: the last good run finished at {before['finished_utc']}, less than {MIN_GAP_MINUTES} minutes ago")
        return {**before, "skipped": True}
    season = season or season_of(now)
    lock = root / "data" / "live.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as held:
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("skipped: another run is in progress in this folder")
            return {**before, "skipped": True}
        return _run(cfg, dcfg, season, now, trigger, before)


def _run(cfg: Config, dcfg, season: int, now: datetime, trigger: str, before: dict) -> dict:
    root, steps, notes, changes = cfg.paths.root, [], [], []
    until = time.monotonic() + RUN_SECONDS

    def step(name: str, args: list[str], tries: int = 1) -> str:
        return shell(name, args, root, steps, tries=tries, until=until)
    out = {"schema": 1, "run_id": uuid.uuid4().hex[:12], "trigger": trigger, "season": season, "started_utc": stamp(now)}
    saved, forecast_state = None, None
    page = root / "site" / "index.html"
    last_page = page.read_bytes() if page.exists() else None
    fresh = {k: before[k] for k in ("sources", "last_result_utc") if k in before}
    try:
        try:
            print(f"[injury record] {state.restore(cfg, dcfg, season)}", flush=True)
        except ValueError as ex:
            raise StepFailed("injury record", str(ex)) from ex
        step("download", ["-m", "nflpred", "data", "update"], tries=3)
        step("download again", ["-m", "nflpred", "data", "update"], tries=2)                                   # catches a file that changed during the first pass
        print(f"[injury record] {state.save(cfg, dcfg, season, stamp())}", flush=True)                         # before the checks: when a row was first seen is true whatever they say
        step("build tables", ["-m", "nflpred", "data", "build"])
        step("validate", ["-m", "nflpred", "data", "validate"])
        extras = gather(cfg, season, notes)
        fresh = freshness(cfg, extras)
        forecast_state, saved, changes = forecast(cfg, season, steps, notes, extras)
        if saved:                                                              # checked before it was written, so it stays whatever happens next
            try:
                step("betting lines", ["experiments/forward/save_lines.py", f"experiments/forward/{saved}"])
            except StepFailed:
                notes.append("the betting lines could not be saved for comparison")
        try:                                                                   # optional: without a key it does nothing; the only step given the key
            step("odds", ["-m", "nflpred.market.odds", str(season)])
        except StepFailed:
            notes.append("the fresh betting lines could not be fetched")
        try:                                                                   # the market track runs in its own process, after the football forecasts are saved, and cannot stop them
            step("market forecasts", ["-m", "nflpred.market.live", str(season)])
        except StepFailed:
            notes.append("the market-informed forecasts could not be updated")
        try:                                                                   # last of the three: it only reads what the other two saved
            step("combined forecasts", ["-m", "nflpred.combined.live", str(season)])
        except StepFailed:
            notes.append("the combined forecasts could not be updated")
        try:                                                                   # shown on the page only; the file keeps the last forecast it got
            step("weather", ["-m", "nflpred.live.weather", str(season)])
        except StepFailed:
            notes.append("the weather forecasts could not be updated")
        step("page", ["-m", "nflpred", "ui", "build"])
        step("check page", ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_ui.py"])
        out |= {"result": "ok", "forecast": forecast_state}
    except Exception as err:                                                   # whatever went wrong, the status says so: a run that dies silently would leave "ok" standing
        ex = err if isinstance(err, StepFailed) else StepFailed(f"after {steps[-1]['step']}" if steps else "start", f"{type(err).__name__}: {_line(err)}")
        if ex is not err:
            traceback.print_exc()
        if last_page is not None:                                              # only the page goes back to the last good one; a saved forecast is never deleted
            page.write_bytes(last_page)
        out |= {"result": "failed", "failed_step": ex.step, "message": ex.detail, "forecast": forecast_state}
    done = stamp()
    good = out["result"] == "ok"
    out |= {**fresh, "finished_utc": done, "steps": steps, "notes": notes, "saved_file": saved, "changes": changes[:60],
            "last_good_utc": done if good else before.get("last_good_utc"), "last_saved_file": saved or before.get("last_saved_file"),
            "last_saved_utc": done if saved else before.get("last_saved_utc"), "failures_in_a_row": 0 if good else int(before.get("failures_in_a_row", 0)) + 1}
    p = status_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1) + "\n")
    log = state.folder(cfg) / f"runs_{season}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as fh:
        fh.write(json.dumps({k: out.get(k) for k in ("run_id", "trigger", "started_utc", "finished_utc", "result", "forecast", "failed_step", "message", "saved_file")}, separators=(",", ":")) + "\n")
    return out
