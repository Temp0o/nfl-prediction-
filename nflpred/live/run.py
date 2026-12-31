"""One unattended run: put the injury record back, refresh, build, validate, save forecasts if anything changed, save the betting lines apart, rebuild the page, write the status.

Every step runs in its own process and is timed. The first failing step stops the run: nothing after it happens, the page keeps the last good forecasts, and
`site/status.json` says what failed and since when, so old information is never presented as current. Trains nothing; never touches the ledgers or an earlier file.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..config import Config
from ..data.settings import load_data_cfg
from . import state

MIN_GAP_MINUTES = 10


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


def shell(step: str, args: list[str], root: Path, steps: list[dict], tries: int = 1, wait: float = 30.0) -> str:
    """Run one command; record how it went; raise StepFailed after the last try."""
    for i in range(tries):
        t0 = time.monotonic()
        r = subprocess.run([sys.executable, *args], cwd=root, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(root)})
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
    meta = dcfg.raw_dir / "injuries" / f"injuries_{season}.csv.meta.json"
    made = extra.to_utc_text(json.loads(meta.read_text()).get("last_modified")) if meta.exists() else None
    return forward.Extras(roster=roster, espn=espn, report_made=None if made is None else datetime.fromisoformat(made.replace("Z", "+00:00")), sources=tuple(found))


def forecast(cfg: Config, season: int, steps: list[dict], notes: list[str]) -> tuple[str, str | None, list[str]]:
    """('ok' | 'unchanged' | 'waiting' | 'idle', file name or None, what changed)"""
    from ..serving.preview import PreviewError
    from ..ui import forward
    t0 = time.monotonic()
    try:
        path = forward.capture(cfg, season, extras=gather(cfg, season, notes), only_if_changed=True)
    except forward.NothingToSave as ex:
        steps.append({"step": "forecast", "ok": True, "seconds": round(time.monotonic() - t0, 1), "detail": str(ex)[:300]})
        print(f"[forecast] {ex}", flush=True)
        return ex.kind, None, []
    except (PreviewError, FileNotFoundError) as ex:                            # no game left to forecast, or next season's model is not fitted yet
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
    out = {"schema": 1, "run_id": uuid.uuid4().hex[:12], "trigger": trigger, "season": season, "started_utc": stamp(now)}
    saved, forecast_state = None, None
    page = root / "site" / "index.html"
    last_page = page.read_bytes() if page.exists() else None
    new_files: list[Path] = []
    try:
        try:
            print(f"[injury record] {state.restore(cfg, dcfg, season)}", flush=True)
        except ValueError as ex:
            raise StepFailed("injury record", str(ex)) from ex
        shell("download", ["-m", "nflpred", "data", "update"], root, steps, tries=3)
        shell("download again", ["-m", "nflpred", "data", "update"], root, steps, tries=2)                      # catches a file that changed during the first pass
        shell("build tables", ["-m", "nflpred", "data", "build"], root, steps)
        shell("validate", ["-m", "nflpred", "data", "validate"], root, steps)
        print(f"[injury record] {state.save(cfg, dcfg, season)}", flush=True)
        forecast_state, saved, changes = forecast(cfg, season, steps, notes)
        if saved:
            path = root / "experiments" / "forward" / saved
            new_files += [path, path.with_name(f"{path.stem}_market_benchmark.json")]
            shell("betting lines", ["experiments/forward/save_lines.py", f"experiments/forward/{saved}"], root, steps)
        shell("page", ["-m", "nflpred", "ui", "build"], root, steps)
        shell("check page", ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_ui.py"], root, steps)
        out |= {"result": "ok", "forecast": forecast_state}
    except StepFailed as ex:
        for f in new_files:                                                    # made seconds ago by this run and never published: a file that fails its check is not kept
            f.unlink(missing_ok=True)
        if last_page is not None:
            page.write_bytes(last_page)
        saved, changes = None, []
        out |= {"result": "failed", "failed_step": ex.step, "message": ex.detail, "forecast": forecast_state}
    done = stamp()
    good = out["result"] == "ok"
    out |= {"finished_utc": done, "steps": steps, "notes": notes, "saved_file": saved, "changes": changes[:60],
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
