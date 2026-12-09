"""`nflpred data ...` subcommands. Heavy imports stay inside the handlers so the CLI starts fast."""
from __future__ import annotations

import sys

from .settings import load_data_cfg


def register(sub) -> None:
    d = sub.add_parser("data", help="Phase 1 data layer: acquire, build, validate")
    ds = d.add_subparsers(dest="data_cmd", required=True)

    u = ds.add_parser("update", help="download or refresh raw files (conditional; replaced versions are kept)")
    u.add_argument("--source", action="append", help="limit to a source (repeatable)")
    u.add_argument("--through", type=int, help="last season to request (default: current NFL season)")
    u.add_argument("--force", action="store_true", help="re-download even if the source reports no change")
    u.set_defaults(fn=cmd_update)

    p = ds.add_parser("prune-superseded", help="delete old raw versions (dry run unless --yes)")
    p.add_argument("--keep", type=int, required=True, help="newest superseded versions to keep per file")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_prune)

    b = ds.add_parser("build", help="build processed tables from raw files")
    b.add_argument("--full", action="store_true", help="ignore the per-season cache")
    b.set_defaults(fn=cmd_build)

    v = ds.add_parser("validate", help="validate processed tables and write a report")
    v.set_defaults(fn=cmd_validate)

    s = ds.add_parser("snapshot", help="freeze the processed tables (requires a passing validation)")
    s.add_argument("--note", default="")
    s.set_defaults(fn=cmd_snapshot)

    st = ds.add_parser("status", help="what is on disk")
    st.set_defaults(fn=cmd_status)

    docs = ds.add_parser("docs", help="regenerate docs/DATA_DICTIONARY.md from the schemas")
    docs.set_defaults(fn=cmd_docs)


def cmd_update(a, cfg) -> int:
    from . import download, ledger, sources
    dcfg = load_data_cfg(cfg)
    items = sources.all_items(a.through, a.source)
    n = len(items)
    done = {"i": 0}

    def progress(o):
        done["i"] += 1
        if o.action != "unchanged":
            print(f"[{done['i']}/{n}] {o.action:12s} {o.key} {o.detail}", flush=True)

    rep = download.update_all(dcfg, items, force=a.force, on_refresh=ledger.record_refresh(dcfg), progress=progress)
    print(f"{rep.count('downloaded')} downloaded, {rep.count('unchanged')} unchanged, {rep.count('same_content')} "
          f"identical, {rep.count('absent')} not published, {len(rep.errors())} errors")
    for e in rep.errors():
        print("ERROR", e.key, e.detail, file=sys.stderr)
    return 1 if rep.errors() else 0


def cmd_prune(a, cfg) -> int:
    from . import download
    dcfg = load_data_cfg(cfg)
    doomed = download.prune_superseded(dcfg, a.keep, a.yes)
    total = sum(b for _, b in doomed)
    verb = "deleted" if a.yes else "would delete (dry run; pass --yes to delete)"
    for p, b in doomed:
        print(f"  {p.relative_to(dcfg.root)}  {b / 1e6:.1f} MB")
    print(f"{verb}: {len(doomed)} files, {total / 1e6:.1f} MB")
    return 0


def cmd_build(a, cfg) -> int:
    from . import build
    return build.build_all(cfg, load_data_cfg(cfg), full=a.full)


def cmd_validate(a, cfg) -> int:
    from . import validate
    return validate.run(cfg, load_data_cfg(cfg))


def cmd_snapshot(a, cfg) -> int:
    from . import validate
    return validate.snapshot(cfg, load_data_cfg(cfg), a.note)


def cmd_status(a, cfg) -> int:
    from . import build
    return build.status(cfg, load_data_cfg(cfg))


def cmd_docs(a, cfg) -> int:
    from . import docs
    return docs.write_dictionary(cfg)
