"""`nflpred predict ...`: register models, issue entries into the ledgers, audit them, and read the official baseline's entries.

Thin wrappers only. There is deliberately NO clock or time option: entries are stamped with the real time. `show` reads only the primary ledger.
"""
from __future__ import annotations

import json


def register(sub) -> None:
    p = sub.add_parser("predict", help="Phase 3 ledgers: register models, issue entries, audit, show (official issuance is held until G2)")
    ps = p.add_subparsers(dest="predict_cmd", required=True)
    r = ps.add_parser("register", help="register a saved model artifact in its role's ledger (before its first entry)")
    r.add_argument("--role", choices=("primary", "shadow"), required=True)
    r.add_argument("--model", required=True, help="model_id of a saved artifact in experiments/models")
    r.set_defaults(fn=cmd_register)
    i = ps.add_parser("issue", help="issue entries for every unplayed game from one snapshot: B0 first, then the frozen shadow")
    i.add_argument("--snapshot", required=True)
    i.add_argument("--scope", choices=("all", "next"), default="all", help="all unplayed games, or only the next slate (no games ahead)")
    i.add_argument("--dry-run", action="store_true", help="build everything, write nothing")
    i.set_defaults(fn=cmd_issue)
    a = ps.add_parser("audit", help="re-derive and check every ledger entry (exit code 1 on any error)")
    a.add_argument("--current-snapshot", help="also report games whose schedule changed since the entry was issued")
    a.set_defaults(fn=cmd_audit)
    s = ps.add_parser("show", help="print the PRIMARY (official baseline) ledger's predictions; never opens the shadow ledger")
    s.add_argument("--game")
    s.add_argument("--status", choices=("official", "provisional", "all"), default="all")
    s.set_defaults(fn=cmd_show)
    t = ps.add_parser("shadow-status", help="count official shadow-paired games toward the pre-registered sample (never scores anything)")
    t.add_argument("--remaining-2026-regular", type=int, default=None, help="unplayed 2026 regular-season games, for the completion projection")
    t.set_defaults(fn=cmd_shadow_status)


def _ctx(cfg):
    from .phase3_config import load_phase3_config
    from .serving import ledger as lg
    from .serving_config import load_serving_config
    sc, p3 = load_serving_config(), load_phase3_config()

    def policy(role):
        names = (sc.primary_model,) if role == "primary" else sc.shadow_models
        return lg.LedgerPolicy(role, names, sc.official_enabled, sc.write_tolerance_seconds, p3.final_minutes_before_kickoff)
    return sc, p3, {r: lg.Ledger(sc.ledger_file(r), policy(r)) for r in ("primary", "shadow")}, policy


def cmd_register(a, cfg) -> int:
    from .serving import ledger as lg
    from .serving import registry
    sc, p3, ledgers, _ = _ctx(cfg)
    models = cfg.paths.experiments / "models"
    art = registry.load_artifact(models, a.model)
    other = "shadow" if a.role == "primary" else "primary"
    other_ids = {r["model_id"] for r in ledgers[other].registrations()}
    e = ledgers[a.role].register(art, lg.file_sha256(registry.artifact_path(models, art.model_id)), other_ledger_model_ids=other_ids)
    print(f"{a.role} ledger: registered {e['model_id']} ({e['model_name']}) params {e['params_hash']} file sha256 {e['artifact_sha256'][:16]}…  seq {e['seq']}")
    return 0


def _active(ledger, models):
    from .serving import ledger as lg
    from .serving import registry
    reg = ledger.active_registration()
    if reg is None:
        return None
    art = registry.load_artifact(models, reg["model_id"])
    if lg.file_sha256(registry.artifact_path(models, art.model_id)) != reg["artifact_sha256"]:
        raise lg.LedgerError(f"{reg['model_id']}: the artifact file differs from its registration")
    return art


def cmd_issue(a, cfg) -> int:
    from .data.settings import load_data_cfg
    from .data.snapshot import SnapshotStore
    from .serving import issue as iss
    from .serving import runner
    from .serving.extract import build_extracts
    from .serving.shadow_f1 import build_f1_extracts
    sc, p3, ledgers, _ = _ctx(cfg)
    models = cfg.paths.experiments / "models"
    store = SnapshotStore(cfg.paths.store, cfg.paths.manifests)
    run = runner.load_run_inputs(cfg, store, a.snapshot, load_data_cfg(cfg).raw_dir)
    commit = runner.code_commit(cfg, require_clean=not a.dry_run)
    builders_by_name = {sc.primary_model: build_extracts, "B0+F1_score_ridge": build_f1_extracts}
    arts, builders = {}, {}
    for role in ("primary", "shadow"):
        art = _active(ledgers[role], models)
        if art is None:
            if role == "primary":
                print("no model is registered in the primary ledger: run `nflpred predict register --role primary --model <id>` first")
                return 2
            print("note: no shadow model is registered; the shadow role is skipped")
            continue
        arts[role], builders[role] = art, builders_by_name[art.model_name]
    print(f"snapshot {run.info.snapshot_id} created {run.info.created_at:%Y-%m-%dT%H:%M:%SZ}, data horizon {run.info.data_horizon:%Y-%m-%dT%H:%M:%SZ}; "
          f"official issuance {'ENABLED' if sc.official_enabled else 'HELD (G2): official-eligible games are reported, not written'}"
          f"{'  [dry run]' if a.dry_run else ''}")
    if "shadow" not in arts:
        ledgers = {"primary": ledgers["primary"]}
    res = iss.issue_all(cfg, p3, run, store, ledgers, arts, builders, commit=commit, scope=a.scope, dry_run=a.dry_run)
    bad = False
    for role, r in res.items():
        if r.error:
            bad = True
            print(f"[{role}] {r.model_id}: FAILED — {r.error}")
            continue
        n_off = sum(s == "official" for _, s, _ in r.written)
        print(f"[{role}] {r.model_id}: wrote {len(r.written)} ({n_off} official, {len(r.written) - n_off} provisional); already recorded {len(r.already_recorded)}; "
              f"held official {len(r.held_official)}; withheld {len(r.withheld)}; started {len(r.started)}; skipped by scope {r.skipped_scope}; {r.seconds:.1f}s")
        for gid, why in r.withheld[:5]:
            print(f"    withheld {gid}: {why}")
        if r.held_official:
            print(f"    held (would be official): {', '.join(r.held_official)}")
    return 1 if bad else 0


def cmd_audit(a, cfg) -> int:
    from .data.settings import load_data_cfg
    from .data.snapshot import SnapshotStore
    from .serving import audit as au
    from .serving import runner
    sc, p3, ledgers, policy = _ctx(cfg)
    models = cfg.paths.experiments / "models"
    store = SnapshotStore(cfg.paths.store, cfg.paths.manifests)
    findings, entries = [], {}
    for role in ("primary", "shadow"):
        f, e = au.audit_role(policy(role), sc.ledger_file(role), models, runner.horizon_dir(cfg), store, cfg.paths.root,
                             serving_official_enabled=sc.official_enabled)
        findings += f
        entries[role] = e
    findings += au.audit_cross(entries["primary"], entries["shadow"])
    if a.current_snapshot:
        run = runner.load_run_inputs(cfg, store, a.current_snapshot, load_data_cfg(cfg).raw_dir)
        for role in ("primary", "shadow"):
            findings += au.schedule_drift(entries[role], run.dim_game)
    for f in findings:
        print(f"{f.level.upper():5s} {f.where}: {f.message}")
    errors = sum(f.level == "error" for f in findings)
    print(f"audit: {errors} error(s), {sum(f.level == 'warn' for f in findings)} warning(s)")
    return 1 if errors else 0


def cmd_show(a, cfg) -> int:
    from .serving import ledger as lg
    sc, _, _, _ = _ctx(cfg)
    rows = [e for e in lg.read_entries(sc.ledger_file("primary"), "primary") if e["kind"] == "prediction"]       # no other ledger file is opened here
    for e in rows:
        p = e["prediction"]
        if a.game and e["game_id"] != a.game or a.status != "all" and p["status"] != a.status:
            continue
        print(json.dumps({"game_id": e["game_id"], "status": p["status"], "prediction_id": p["prediction_id"], "model_id": p["model_id"],
                          "issued_at": p["issued_at"], "as_of": p["as_of"], "p_home_win": p["p_home_win"], "margin_mean": p["margin_mean"],
                          "margin_sd": p["margin_sd"], "projection": p["projection"]}, sort_keys=True))
    return 0


def cmd_shadow_status(a, cfg) -> int:
    from .serving import ledger as lg
    from .serving import shadow_status
    sc, p3, _, _ = _ctx(cfg)
    required = p3.raw["f1_shadow"]["min_official_paired_games"]
    st = shadow_status.shadow_status(lg.read_entries(sc.ledger_file("primary"), "primary"), lg.read_entries(sc.ledger_file("shadow"), "shadow"),
                                     required, a.remaining_2026_regular)
    print(json.dumps(st, indent=1, sort_keys=True))
    return 0
