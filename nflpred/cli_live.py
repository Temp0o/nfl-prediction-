"""`python -m nflpred live ...`: the whole routine in one command, for a person or a scheduler."""
from __future__ import annotations

import json


def register(sub) -> None:
    p = sub.add_parser("live", help="refresh everything, save forecasts if something changed, rebuild the page, write the status")
    ls = p.add_subparsers(dest="live_cmd", required=True)
    r = ls.add_parser("run", help="one full run (about 3 minutes from an empty data folder)")
    r.add_argument("--force", action="store_true", help="run even if the last good run was minutes ago")
    r.add_argument("--trigger", default="manual", help="recorded in the status: schedule, manual, push ...")
    r.add_argument("--season", type=int)
    r.set_defaults(fn=cmd_run)
    s = ls.add_parser("status", help="when the last run was, whether it worked, and what it saved")
    s.set_defaults(fn=cmd_status)


def cmd_run(a, cfg) -> int:
    from .live import run
    out = run.run(cfg, force=a.force, trigger=a.trigger, season=a.season)
    if out.get("skipped"):
        return 0
    print(json.dumps({k: out.get(k) for k in ("result", "forecast", "saved_file", "failed_step", "message", "notes")}))
    return 0 if out["result"] == "ok" else 1


def cmd_status(a, cfg) -> int:
    from .live import run
    s = run.read_status(cfg)
    if not s:
        print("no run recorded yet")
        return 1
    print(f"last run   {s['finished_utc']}  {s['result']}" + (f" at step {s['failed_step']}: {s['message']}" if s["result"] != "ok" else f" (forecast: {s['forecast']})"))
    print(f"last good  {s.get('last_good_utc')}\nlast saved {s.get('last_saved_file')}")
    for n in s.get("notes", []):
        print(f"note: {n}")
    return 0
