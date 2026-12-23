"""`nflpred predict ...`: register models, issue entries into the ledgers, audit them, and read the official baseline's entries.

Thin wrappers only. There is deliberately NO clock or time option: entries are stamped with the real time. `show` reads only the primary ledger.
"""
from __future__ import annotations

import json


# Every weekday an NFL game has been played on: Friday, Saturday and Wednesday games (holidays, late season) need arming like any other.
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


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
    a.add_argument("--current-snapshot", help="also report games whose schedule changed since the entry was issued, and games whose window closed with no "
                                              "official entry and no recorded closure (the schedule comes from this snapshot)")
    a.set_defaults(fn=cmd_audit)
    s = ps.add_parser("show", help="print the PRIMARY (official baseline) ledger's predictions; never opens the shadow ledger")
    s.add_argument("--game")
    s.add_argument("--status", choices=("official", "provisional", "all"), default="all")
    s.set_defaults(fn=cmd_show)
    c = ps.add_parser("close-windows", help="record, permanently, every EXPECTED production window that ended with no official entry (D13, D15); refused while "
                                           "official issuance is held; held windows are never recorded; never builds a prediction")
    c.add_argument("--snapshot", required=True, help="the snapshot whose schedule says which games have kicked off")
    c.add_argument("--dry-run", action="store_true", help="list what would be recorded; write nothing")
    c.set_defaults(fn=cmd_close_windows)
    sr = ps.add_parser("start-rollout", help="record in both ledgers the moment official issuance actually becomes active (D15); refused while official_enabled is false; "
                                             "needs a clean tree at the commit that holds the enabled config")
    sr.add_argument("--dry-run", action="store_true", help="show what would be recorded; write nothing")
    sr.set_defaults(fn=cmd_start_rollout)
    ar = ps.add_parser("arm-slate", help="declare, before its first window opens, that official entries are expected for a slate (or --disarm it) (D15)")
    ar.add_argument("--snapshot", required=True, help="the snapshot whose schedule lists the slate's games")
    ar.add_argument("--week", type=int, required=True)
    ar.add_argument("--slate", choices=WEEKDAYS, required=True, help="the games whose US-Eastern kickoff day is this")
    ar.add_argument("--disarm", action="store_true", help="withdraw the expectation (only strictly before the slate's first final cutoff; allowed while official issuance is held, whereas arming is not)")
    ar.add_argument("--dry-run", action="store_true", help="list the games and what would be recorded; write nothing")
    ar.set_defaults(fn=cmd_arm_slate)
    w = ps.add_parser("window-snapshot", help="snapshot the validated Phase 1 tables plus a window stamp: a NEW snapshot completed now, even when no table changed")
    w.add_argument("--note", default="")
    w.set_defaults(fn=cmd_window_snapshot)
    u = ps.add_parser("rules", help="print the complete official-eligibility rule: every condition, what happens if it is unmet, where it is enforced, which tests prove it")
    u.set_defaults(fn=cmd_rules)
    v = ps.add_parser("preview", help="READ-ONLY: the registered model's picks for upcoming games, from the tables on disk; records nothing")
    v.add_argument("--week", type=int, help="default: the next week with unplayed games")
    v.add_argument("--season", type=int, help="default: the earliest season with unplayed games")
    v.add_argument("--all", action="store_true", dest="all_weeks", help="every game still to be played")
    v.add_argument("--json", action="store_true", help="machine-readable rows instead of the table")
    v.set_defaults(fn=cmd_preview)
    e = ps.add_parser("eligibility", help="READ-ONLY dry run: which upcoming games are official-eligible and why not; builds in memory, writes nothing")
    e.add_argument("--snapshot", required=True)
    e.add_argument("--week", type=int, help="default: the next week with unplayed games")
    e.add_argument("--slate", choices=("all", *WEEKDAYS), default="all", help="only games whose US-Eastern kickoff day is this")
    e.add_argument("--simulate-window", action="store_true",
                   help="also run the named window scenarios: SIMULATIONS that claim sweep/snapshot/issue times relative to each cutoff (not predictions)")
    e.set_defaults(fn=cmd_eligibility)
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
        print(f"[{role}] {r.model_id}: {'would write' if a.dry_run else 'wrote'} {len(r.written)} ({n_off} official, {len(r.written) - n_off} provisional); already recorded {len(r.already_recorded)}; "
              f"held official {len(r.held_official)}; withheld {len(r.withheld)}; started {len(r.started)}; skipped by scope {r.skipped_scope}; {r.seconds:.1f}s")
        for gid, why in r.withheld[:5]:
            print(f"    withheld {gid}: {why}")
        if r.held_official:
            why = sorted(set(r.held_why.values()))
            print(f"    held (would be official, an intended hold, not a failure; {'; '.join(why)}): {', '.join(r.held_official)}")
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
    run = runner.load_run_inputs(cfg, store, a.current_snapshot, load_data_cfg(cfg).raw_dir) if a.current_snapshot else None
    for role in ("primary", "shadow"):
        f, e = au.audit_role(policy(role), sc.ledger_file(role), models, runner.horizon_dir(cfg), store, cfg.paths.root,
                             serving_official_enabled=sc.official_enabled, schedule=run.dim_game if run is not None else None)
        findings += f
        entries[role] = e
    findings += au.audit_cross(entries["primary"], entries["shadow"])
    if run is not None:
        for role in ("primary", "shadow"):
            findings += au.schedule_drift(entries[role], run.dim_game)
    for f in findings:
        print(f"{f.level.upper():5s} {f.where}: {f.message}")
    errors = sum(f.level == "error" for f in findings)
    print(f"audit: {errors} error(s), {sum(f.level == 'warn' for f in findings)} warning(s)")
    return 1 if errors else 0


def cmd_close_windows(a, cfg) -> int:
    from .data.settings import load_data_cfg
    from .data.snapshot import SnapshotStore
    from .serving import runner, windows
    sc, p3, ledgers, _ = _ctx(cfg)
    store = SnapshotStore(cfg.paths.store, cfg.paths.manifests)
    run = runner.load_run_inputs(cfg, store, a.snapshot, load_data_cfg(cfg).raw_dir)
    print(f"schedule from snapshot {run.info.snapshot_id}; official issuance {'ENABLED' if sc.official_enabled else 'HELD (D10): nothing is recorded, every passed window is a HELD window, not a missed one'}"
          f"{'  [dry run: nothing is written]' if a.dry_run else ''}")
    bad = False
    for role, led in ledgers.items():
        rep = windows.close_due(led, run.dim_game, run.info.snapshot_id, dry_run=a.dry_run)
        print(f"[{role}] {'would record' if a.dry_run else 'recorded'} {len(rep.closed)} missed expected window(s); already recorded {len(rep.already_closed)}; "
              f"has an official entry {len(rep.has_official)}; HELD (not recorded) {len(rep.held)}; refused {len(rep.refused)}"
              + ("; no registered model yet" if rep.none_due and not led.registrations() else ""))
        for gid in rep.closed[:12]:
            print(f"    {'would record' if a.dry_run else 'recorded'} missed expected window {gid}")
        reasons = sorted({w for _, w in rep.held})
        if rep.held:
            print(f"    held, intentional, never recorded as missed ({'; '.join(reasons)}): {', '.join(g for g, _ in rep.held[:8])}{' ...' if len(rep.held) > 8 else ''}")
        for gid, why in rep.refused:
            bad = True
            print(f"    REFUSED {gid}: {why}")
    return 1 if bad else 0


def _config_sha256() -> str:
    import hashlib
    from .serving_config import SERVING_CONFIG
    return hashlib.sha256(SERVING_CONFIG.read_bytes()).hexdigest()


def cmd_start_rollout(a, cfg) -> int:
    from .serving import ledger as lg
    from .serving import runner
    sc, p3, ledgers, _ = _ctx(cfg)
    if not sc.official_enabled:
        print("refused: official issuance is held (config/serving.toml official_enabled = false). The rollout cannot be started, and every window that passes "
              "under the hold is a held window, never recorded as missed.")
        return 1
    try:
        commit = runner.code_commit(cfg, require_clean=True)
    except RuntimeError as e:
        print(f"refused: {e}")
        return 1
    sha = _config_sha256()
    bad = False
    for role, led in ledgers.items():
        if a.dry_run:
            m = next((e for e in led.entries() if e["kind"] == "rollout_started"), None)
            print(f"[{role}] would {'keep the existing marker from ' + m['activated_at'] if m else 'record the rollout marker (commit ' + commit[:10] + ', config sha256 ' + sha[:12] + ')'}  [dry run]")
            continue
        try:
            e, new = led.start_rollout(code_commit=commit, serving_config_sha256=sha)
        except lg.LedgerError as ex:
            bad = True
            print(f"[{role}] REFUSED: {ex}")
            continue
        print(f"[{role}] {'recorded' if new else 'already recorded'}: official issuance active since {e['activated_at']} (seq {e['seq']}, commit {e['code_commit'][:10]}, config sha256 {e['serving_config_sha256'][:12]})")
    return 1 if bad else 0


def cmd_arm_slate(a, cfg) -> int:
    from .data.settings import load_data_cfg
    from .data.snapshot import SnapshotStore
    from .serving import eligibility as el
    from .serving import ledger as lg
    from .serving import runner
    sc, p3, ledgers, _ = _ctx(cfg)
    store = SnapshotStore(cfg.paths.store, cfg.paths.manifests)
    run = runner.load_run_inputs(cfg, store, a.snapshot, load_data_cfg(cfg).raw_dir)
    now = runner.utc_now()
    first = el.upcoming(run, now, week=a.week)
    if first.empty:
        print(f"no upcoming games in week {a.week}")
        return 1
    dg = run.dim_game
    wk = dg[(dg["season"] == first["season"].iloc[0]) & (dg["week"] == a.week)]                  # the WHOLE slate, including any game that has already kicked off
    wk = wk[[el.slate_of(k) == a.slate for k in wk["kickoff_utc"]]].sort_values("kickoff_utc")
    if wk.empty:
        print(f"no {a.slate} games in week {a.week}")
        return 1
    import pandas as pd
    games = [(r.game_id, pd.Timestamp(r.kickoff_utc).to_pydatetime()) for r in wk.itertuples(index=False)]
    action = "disarm" if a.disarm else "arm"
    print(f"{action} {a.slate} slate of {int(first['season'].iloc[0])} week {a.week} from snapshot {run.info.snapshot_id}: {len(games)} game(s), "
          f"first final cutoff {min(el.final_cutoff(k, p3.final_minutes_before_kickoff) for _, k in games):%Y-%m-%d %H:%MZ}"
          f"{'  [dry run]' if a.dry_run else ''}")
    bad = False
    for role, led in ledgers.items():
        if a.dry_run:
            if action == "arm" and not sc.official_enabled:
                bad = True
                print(f"[{role}] would be REFUSED: official issuance is held (official_enabled = false): nothing can be armed (a slate can still be disarmed before its first final cutoff)  [dry run]")
            else:
                print(f"[{role}] would {action}: {', '.join(g for g, _ in games)}")
            continue
        try:
            e, new = led.arm_slate(games, season=int(first["season"].iloc[0]), week=a.week, slate=a.slate, schedule_snapshot_id=run.info.snapshot_id, action=action)
        except lg.LedgerError as ex:
            bad = True
            print(f"[{role}] REFUSED: {ex}")
            continue
        print(f"[{role}] {action + 'ed' if new else 'already recorded'}: {len(e['games'])} game(s) (seq {e['seq']}, recorded {e['recorded_at']})")
    return 1 if bad else 0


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


def cmd_rules(a, cfg) -> int:
    from .serving import rules
    print(rules.render())
    return 0


def _short(game_id: str) -> str:
    return game_id.split("_", 2)[2] if game_id.count("_") >= 2 else game_id


def _print_checks(checks, *, held_note) -> None:
    from .serving import eligibility as el
    ids = ("O1", "O2", "O4", "O5", "O7", "O8", "O9", "O10", "O11", "O13", "O14", "O15")
    print(f"  {'game':<10} {'kickoff UTC':<17} {'cutoff UTC':<17} {'window':<7} {'outcome':<18} " + " ".join(f"{i:>3}" for i in ids) + "  why not official / note")
    for c in checks:
        cells = " ".join(f"{('Y' if c.rule_state.get(i) else 'N') if c.rule_state.get(i) is not None else '-':>3}" for i in ids) if c.rule_state else " ".join("  -" for _ in ids)
        note = ", ".join(c.reasons) if c.reasons and c.outcome != el.ELIGIBLE else (c.detail[:70] if c.detail else "")
        if c.outcome == el.ELIGIBLE:
            note = held_note(c) if callable(held_note) else held_note
        print(f"  {_short(c.game_id):<10} {c.kickoff:%m-%d %H:%MZ}     {c.final_cutoff:%m-%d %H:%MZ}     {c.window:<7} {c.outcome:<18} {cells}  {note}")


def _evidence_lines(checks) -> None:
    for c in checks:
        ev = c.evidence
        if not ev:
            continue
        bases = ev["elo"]
        extra = f"; rating inputs {ev['rating_inputs']['n_games']} games bases {ev['rating_inputs']['bases']}" if "rating_inputs" in ev else ""
        if ev.get("estimated"):
            e = ev["estimated"]
            extra += f"; estimated-time records {e['n']} (unbounded {e['n_unbounded']}, latest upper bound {str(e['max_upper_bound'])[:16]}Z via {e['binding_game_id']})"
        print(f"    {_short(c.game_id):<9} Elo sources home {bases['home'][0]} known {str(bases['home'][1])[:16]}Z, away {bases['away'][0]} known {str(bases['away'][1])[:16]}Z; "
              f"roof history {ev['indoor_records']} records ({ev['indoor_disallowed']} disallowed); latest input known {str(ev['max_input_known_at'])[:16]}Z; "
              f"games ahead {ev['games_ahead']['home']}/{ev['games_ahead']['away']}; schedule {ev['witness_reason']}; defensible={ev['records_defensible']}{extra}")


def cmd_eligibility(a, cfg) -> int:
    from .data.settings import load_data_cfg
    from .data.snapshot import SnapshotStore
    from .serving import eligibility as el
    from .serving import runner
    from .serving.extract import build_extracts
    from .serving.shadow_f1 import build_f1_extracts
    sc, p3, ledgers, _ = _ctx(cfg)
    models = cfg.paths.experiments / "models"
    store = SnapshotStore(cfg.paths.store, cfg.paths.manifests)
    run = runner.load_run_inputs(cfg, store, a.snapshot, load_data_cfg(cfg).raw_dir)
    commit = runner.code_commit(cfg, require_clean=False)
    now = runner.utc_now()
    games = el.upcoming(run, now, week=a.week, slate=a.slate)
    info = run.info
    print(f"READ-ONLY check. No entry is written; no ledger is opened for writing. Real time {now:%Y-%m-%dT%H:%M:%SZ}.")
    print(f"snapshot {info.snapshot_id} completed {info.created_at:%Y-%m-%dT%H:%M:%SZ}; data horizon {info.data_horizon:%Y-%m-%dT%H:%M:%SZ} "
          f"(basis {info.horizon_basis}; latest fetch {info.latest_fetch:%Y-%m-%dT%H:%M:%SZ}; fetch kinds {info.raw_fetch_kinds})")
    print(f"official issuance: {'ENABLED' if sc.official_enabled else 'HELD (config/serving.toml official_enabled = false): an official-eligible game is reported, never written'}")
    if games.empty:
        print("no upcoming games")
        return 0
    ids = list(games["game_id"])
    print(f"{len(ids)} game(s): week {int(games['week'].iloc[0])}, slate {a.slate}")
    builders_by_name = {sc.primary_model: build_extracts, "B0+F1_score_ridge": build_f1_extracts}
    from .serving import rollout
    from .predictions.types import iso

    def held_for(role):
        """Per game: would an official entry be written for it? Judged from the ledger's own marker and arming entries (D15); reads only."""
        entries = ledgers[role].entries()

        def note(c):
            if not sc.official_enabled:
                return "HELD: official_enabled = false"
            cls = rollout.classify(entries, c.game_id, iso(c.kickoff), c.final_cutoff)
            return "would be written" if cls == rollout.EXPECTED else f"HELD: {rollout.EXPLAIN[cls]}"
        return note
    arts = {}
    for role in ("primary", "shadow"):
        art = _active(ledgers[role], models)
        if art is not None:
            arts[role] = art
    for role, art in arts.items():
        builder = builders_by_name[art.model_name]
        print(f"\n== REAL STATE, {role} {art.model_name} {art.model_id} ==")
        checks = el.check_games(cfg, p3, run, store, art, builder, role=role, timeline_for=el.real_timeline(run, now), game_ids=ids, commit=commit)
        _print_checks(checks, held_note=held_for(role))
        n = {}
        for c in checks:
            n[c.outcome] = n.get(c.outcome, 0) + 1
        print(f"  summary: {n}")
        _evidence_lines(checks[:3] if not a.simulate_window else checks)
    if a.simulate_window:
        print("\n########## SIMULATION: every time below is a CLAIM about a window that has not happened; nothing here was issued or can be written ##########")
        for role, art in arts.items():
            builder = builders_by_name[art.model_name]
            for sc_ in el.SCENARIOS:
                checks = el.simulate(cfg, p3, run, store, art, builder, role=role, scenario=sc_, game_ids=ids, commit=commit)
                n = {}
                for c in checks:
                    n[c.outcome] = n.get(c.outcome, 0) + 1
                reasons = sorted({r for c in checks for r in c.reasons})
                ok = all(c.outcome == sc_.expect for c in checks)
                print(f"\n[{role}] scenario {sc_.name}: {sc_.text}\n  expected {sc_.expect} for every game: {'MATCHES' if ok else 'DOES NOT MATCH'}; outcomes {n}; reasons {reasons}")
                if sc_.name == "on_time":
                    _print_checks(checks, held_note=held_for(role))
                    _evidence_lines(checks)
                elif not ok:
                    _print_checks(checks, held_note=held_for(role))
    return 0


def cmd_window_snapshot(a, cfg) -> int:
    import tempfile

    from .data.settings import load_data_cfg
    from .data.snapshot import SnapshotStore
    from .serving import runner, window
    dcfg = load_data_cfg(cfg)
    try:
        files, raw_manifest, base = window.phase1_inputs(dcfg)
    except window.WindowSnapshotError as e:
        print(str(e))
        return 2
    store = SnapshotStore(cfg.paths.store, cfg.paths.manifests)
    with tempfile.TemporaryDirectory() as tmp:
        snap = window.create_window_snapshot(store, files, raw_manifest=raw_manifest, checks_path=dcfg.source_checks, base_source=base,
                                             note=a.note or "Phase 1 processed tables + serving window stamp", stage_dir=tmp, now=runner.utc_now())
    info = runner.load_run_inputs(cfg, store, snap.id, dcfg.raw_dir).info
    print(f"{snap.id}  completed {info.created_at:%Y-%m-%dT%H:%M:%SZ}  ({len(snap.files)} files, {len(snap.files) - 1} Phase 1 tables + window stamp)")
    print(f"data horizon {info.data_horizon:%Y-%m-%dT%H:%M:%SZ} = the oldest source verification (basis {info.horizon_basis}); latest fetch {info.latest_fetch:%Y-%m-%dT%H:%M:%SZ}; "
          f"{info.n_raw_files} sources; raw fetch kinds {info.raw_fetch_kinds}")
    return 0


def _validation_warnings(dcfg) -> list[str]:
    """Plain statements about the tables' last validation, read from files only. A preview is shown either way: it records nothing."""
    import csv

    from .data.build import load_state
    if not dcfg.validation_status.exists():
        return ["the tables have never been validated (run `nflpred data validate`)"]
    status = json.loads(dcfg.validation_status.read_text())
    out = []
    current = {n: t["sha256"] for n, t in load_state(dcfg)["tables"].items()}
    if status.get("table_sha256") != current:
        out.append("the tables changed since the last validation (run `nflpred data validate`)")
    if not status.get("ok"):
        path = dcfg.reports_dir / str(status.get("report")) / "checks.csv"
        failed = []
        if path.exists():
            with path.open(newline="") as fh:
                failed = [f"{r['name']}: {r['detail']}" for r in csv.DictReader(fh) if r["level"] == "ERROR" and r["ok"] != "True"]
        out.append("the last data validation FAILED, so no snapshot can be made" + "".join(f"\n  - {f}" for f in failed))
    return out


def cmd_preview(a, cfg) -> int:
    from .data.pregame import PregameData
    from .data.settings import load_data_cfg
    from .serving import preview as pv
    from .serving import runner
    _, _, ledgers, _ = _ctx(cfg)
    art = _active(ledgers["primary"], cfg.paths.experiments / "models")
    if art is None:
        print("no model is registered in the primary ledger: run `nflpred predict register --role primary --model <id>` first")
        return 2
    dcfg = load_data_cfg(cfg)
    data = PregameData(cfg, dcfg)
    try:
        dim_game, team_game = data.table("dim_game"), data.table("team_game")
    except FileNotFoundError as ex:
        print(f"the data tables are not built ({ex}): run `nflpred data update`, then `nflpred data build`")
        return 2
    now = runner.utc_now()
    try:
        rows = pv.preview_rows(cfg, art, dim_game, team_game, now=now, season=a.season, week=a.week, all_weeks=a.all_weeks)
    except pv.PreviewError as ex:
        print(ex)
        return 1
    warnings = _validation_warnings(dcfg)
    n_missing = len(pv.missing_results(dim_game, now))
    if n_missing:
        warnings.insert(0, f"{n_missing} game(s) that should be over have no result in your data: run `nflpred data update` and `data build`")
    if a.json:
        print(json.dumps({"recorded": False, "model_id": art.model_id, "as_of": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "warnings": warnings,
                          "games": rows}, indent=1))
        return 0
    print(pv.render(rows, model_id=art.model_id, model_name=art.model_name, as_of=now, warnings=warnings))
    return 0
