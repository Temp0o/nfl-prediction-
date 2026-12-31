"""Command line: python -m nflpred <command>. Kept deliberately small."""
from __future__ import annotations

import argparse
import sys

from .config import load_config
from .data import legacy
from .data.snapshot import SnapshotStore
from .evaluation import baseline_suite as bs
from .evaluation.compare import compare_runs
from .tracking import load_records


def _store(cfg) -> SnapshotStore:
    return SnapshotStore(cfg.paths.store, cfg.paths.manifests)


def cmd_snapshot(a, cfg):
    store = _store(cfg)
    if a.action == "create-legacy":
        snap = legacy.snapshot_from_disk(cfg, store)
        print(f"{snap.id}  ({len(snap.files)} files)")
    elif a.action == "restore-legacy":
        golden = bs.load_golden()
        snap = legacy.restore_from_git(cfg, store, golden["meta"]["snapshot_files"])
        print(f"restored {snap.id} from git {legacy.BASELINE_COMMIT}; matches golden: {snap.id == golden['meta']['snapshot_id']}")
    elif a.action == "verify":
        problems = store.verify(a.id)
        print("OK" if not problems else "\n".join(problems))
        return 1 if problems else 0


def cmd_baseline(a, cfg):
    store = _store(cfg)
    golden = bs.load_golden()
    snap_id = a.snapshot or golden["meta"]["snapshot_id"]
    if not store.exists(snap_id):
        print(f"snapshot {snap_id} not in the local store; run: python -m nflpred snapshot restore-legacy", file=sys.stderr)
        return 2
    if a.action == "run":
        results = bs.run_baseline_suite(cfg, store, snap_id, log=not a.no_log)
        for r in results:
            rec = r.record
            if rec["kind"] == "rule_baselines":
                acc = ", ".join(f"{k}={v['accuracy']['value']:.4f}" for k, v in rec["rules"].items())
                print(f"{rec['window']:20s} rules: {acc}")
            else:
                m = rec["metrics"]
                print(f"{rec['window']:20s} {rec['model']['name']:26s} n={m['n']} acc={m['accuracy']['value']:.4f} "
                      f"[{m['accuracy']['ci_low']:.3f},{m['accuracy']['ci_high']:.3f}] ll={m['logloss']['value']:.4f} "
                      f"[{m['logloss']['ci_low']:.4f},{m['logloss']['ci_high']:.4f}]")
    elif a.action == "verify":
        rep = bs.verify_against_golden(cfg, store, golden, snap_id)
        bad = [r for r in rep if not (r["n_match"] and r["metrics_match"] and r["game_ids_match"])]
        for r in rep:
            flag = "OK " if r not in bad else "FAIL"
            print(f"{flag} {r['window']:15s} {r['model']:26s} max|diff|={r['max_abs_diff']:.2e} "
                  f"bitwise={'yes' if r['bitwise_predictions_match'] else 'no'}")
        print(f"\n{len(rep) - len(bad)}/{len(rep)} configurations reproduce the original results")
        return 1 if bad else 0


def cmd_runs(a, cfg):
    for r in load_records(cfg.paths.run_records):
        if r["kind"] == "model_eval":
            m = r["metrics"]
            print(f"{r['run_id']:70s} {r['purpose']:20s} ll={m['logloss']['value']:.4f} acc={m['accuracy']['value']:.4f}")
        else:
            print(f"{r['run_id']:70s} {r['purpose']:20s} ({r['kind']})")


def cmd_compare(a, cfg):
    d = compare_runs(a.candidate.split(","), a.reference.split(","), cfg)
    print(f"mean log-loss diff (candidate - reference): {d.mean_diff:+.4f}  "
          f"{int(cfg.promotion.ci_level * 100)}% CI [{d.ci_low:+.4f}, {d.ci_high:+.4f}]  games={d.n_games}")
    print(f"seasons won: {d.season_consistency:.0%} of {d.n_seasons}")
    print("PROMOTE" if d.promote else "DO NOT PROMOTE", "-", "; ".join(d.reasons))
    return 0 if d.promote else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="nflpred")
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot"); s.add_argument("action", choices=["create-legacy", "restore-legacy", "verify"])
    s.add_argument("id", nargs="?"); s.set_defaults(fn=cmd_snapshot)
    b = sub.add_parser("baseline"); b.add_argument("action", choices=["run", "verify"])
    b.add_argument("--snapshot"); b.add_argument("--no-log", action="store_true"); b.set_defaults(fn=cmd_baseline)
    r = sub.add_parser("runs"); r.set_defaults(fn=cmd_runs)
    c = sub.add_parser("compare"); c.add_argument("--candidate", required=True)
    c.add_argument("--reference", required=True); c.set_defaults(fn=cmd_compare)
    from .data import cli_data
    cli_data.register(sub)
    from . import cli_phase2
    cli_phase2.register(sub)
    from . import cli_phase3
    cli_phase3.register(sub)
    from . import cli_predict
    cli_predict.register(sub)
    from . import cli_ui
    cli_ui.register(sub)
    from . import cli_live
    cli_live.register(sub)
    a = p.parse_args(argv)
    return a.fn(a, load_config(a.config)) or 0


if __name__ == "__main__":
    sys.exit(main())
