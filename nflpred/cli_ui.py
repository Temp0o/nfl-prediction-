"""`python -m nflpred ui ...`: fit the yearly model once, save the week's forecasts before kickoff, build the page, open it locally."""
from __future__ import annotations

from pathlib import Path


def register(sub) -> None:
    p = sub.add_parser("ui", help="the web page: save the week's forecasts, build the page, serve it on this computer")
    us = p.add_subparsers(dest="ui_cmd", required=True)
    f = us.add_parser("fit", help="fit and save QB2 for a season, once, when the season before it is complete (never overwrites)")
    f.add_argument("--season", type=int, required=True)
    f.set_defaults(fn=cmd_fit)
    c = us.add_parser("capture", help="save QB2's and B0's forecasts for the next week's games that have not kicked off (a new file each time)")
    c.add_argument("--week", type=int)
    c.add_argument("--season", type=int, help="default: the season of the next game")
    c.set_defaults(fn=cmd_capture)
    b = us.add_parser("build", help="write site/index.html from the saved files")
    b.add_argument("--out", type=Path)
    b.set_defaults(fn=cmd_build)
    s = us.add_parser("serve", help="show the page at http://127.0.0.1:8000 (this computer only)")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)


def cmd_fit(a, cfg) -> int:
    from .ui import model_store
    try:
        print(model_store.fit_and_save(cfg, a.season))
    except (FileExistsError, ValueError) as ex:
        print(ex)
        return 1
    return 0


def _next_season(cfg) -> int:
    import pandas as pd
    from .data.pregame import PregameData
    from .data.settings import load_data_cfg
    d = PregameData(cfg, load_data_cfg(cfg)).table("dim_game")
    up = d[pd.to_datetime(d["kickoff_utc"], utc=True) > pd.Timestamp.now(tz="UTC")]
    if up.empty:
        raise ValueError("no upcoming game in the schedule on disk: run `python -m nflpred data update` and `data build`")
    return int(up.sort_values("kickoff_utc")["season"].iloc[0])


def cmd_capture(a, cfg) -> int:
    from .serving.preview import PreviewError
    from .ui import forward
    try:
        print(forward.capture(cfg, a.season or _next_season(cfg), a.week))
    except (FileNotFoundError, ValueError, PreviewError) as ex:
        print(ex)
        return 1
    return 0


def cmd_build(a, cfg) -> int:
    from .ui import page
    try:
        print(page.build(cfg, a.out))
    except FileNotFoundError as ex:
        print(ex)
        return 1
    return 0


def cmd_serve(a, cfg) -> int:
    import functools
    import http.server
    from .ui import page
    path = page.page_path(cfg)
    if not path.exists():
        print("the page has not been built: run `python -m nflpred ui build` first")
        return 1
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(path.parent))
    try:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler)
    except OSError as ex:
        print(f"port {a.port} cannot be used ({ex.strerror}): try `--port {a.port + 1}`")
        return 1
    with srv:
        print(f"http://127.0.0.1:{a.port}  (Ctrl+C stops it)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
