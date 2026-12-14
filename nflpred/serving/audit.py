"""Audit the ledgers: everything an entry claims is re-derived from the entry itself plus the committed artifact, never trusted.

Checks per ledger: the hash chain; that the committed (git HEAD) version of the file is an exact prefix of the working file (so nothing was
truncated or rewritten since the last commit); registrations match the artifact files on disk (SHA-256, parameter hash, role, training window
strictly before the target season); every prediction rebuilds to the identical `prediction_id` from its stored extract; every input record was
known strictly before `as_of` on an allowed basis; `max_input_known_at` is recomputed from those records; `written_at` is consistent with
`issued_at` and before kickoff; the data horizon matches the snapshot's durable horizon file; the schedule witness (if any) was completed before
`as_of`; at most one official entry per game. Across ledgers: no model or prediction id appears in both.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from ..data.snapshot import SnapshotError, SnapshotStore
from ..features import provenance as prov
from ..predictions.artifact import ArtifactError, ModelArtifact
from ..predictions.engine import estimated_bound_problem, legacy_extract, provenance_summary
from ..predictions.types import ContractError, OfficialPrediction, iso, utc
from . import horizon
from . import ledger as lg
from . import registry, rollout, windows


@dataclass(frozen=True)
class Finding:
    level: str            # "error" | "warn" | "info"
    where: str
    message: str


def _known_times(ex: dict) -> list[tuple[str, str | None]]:
    out = [(f"elo.{s}", ex["elo"][s]["known_at"]) for s in ("home", "away")]
    out.append(("indoor", ex["indoor"]["max_known_at"]))
    if "ratings" in ex:
        out.append(("ratings", ex["ratings"]["provenance"]["max_known_at"]))
    return out


def _committed_prefix(path: Path, repo_root: Path) -> tuple[str, str]:
    """('ok'|'new'|'diverged'|'unknown', detail) comparing the committed version of `path` with the working file."""
    try:
        rel = path.resolve().relative_to(repo_root.resolve())
        r = subprocess.run(["git", "show", f"HEAD:{rel.as_posix()}"], cwd=repo_root, capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError, ValueError):
        return "unknown", "git is not available"
    if r.returncode != 0:
        return "new", "not committed yet"
    work = path.read_bytes() if path.exists() else b""
    return ("ok", f"{len(r.stdout)} committed bytes are an exact prefix") if work.startswith(r.stdout) else \
        ("diverged", f"the working file does not begin with the {len(r.stdout)} committed bytes (lines edited, removed or rewritten)")


def audit_windows(F: list[Finding], role: str, entries: list[dict], policy: lg.LedgerPolicy, now, official_enabled: bool | None,
                  schedule: pd.DataFrame | None = None) -> None:
    """Decisions D13 and D15: the rollout marker, the armed slates, the persistent record of missed (EXPECTED) windows, and the plain reporting of
    held windows. Every classification is re-derived from the entries with `rollout.classify`; `official_enabled` (today's flag) only sets the severity of
    an unrecorded expected window and never changes how any window is classified. Appends findings to F."""
    last = None
    for e in entries:
        t = windows.entry_time(e)
        if t is None:
            continue
        if last is not None and utc(t) < last:
            F.append(Finding("error", f"{role}#{e['seq']}", "entry time goes backwards: an entry is dated before the one that precedes it"))
        last = utc(t)
    began = windows.began_at(entries)
    regs = [e for e in entries if e["kind"] == "registration"]
    mins = timedelta(minutes=int(policy.final_minutes_before_kickoff))

    # ---- the rollout marker (D15): when official issuance actually became active
    markers = [e for e in entries if e["kind"] == rollout.KIND_MARKER]
    for n, m in enumerate(markers):
        where = f"{role}#{m['seq']}"
        if n:
            F.append(Finding("error", where, "a second rollout marker: a ledger has one activation marker and the first one stands"))
            continue
        problem = rollout.marker_problem(m)
        if problem:
            F.append(Finding("error", where, f"rollout marker is not usable: {problem}"))
        if not regs or m["seq"] < regs[0]["seq"]:
            F.append(Finding("error", where, "the rollout marker precedes the first model registration"))
        try:
            if utc(m["activated_at"]) > now:
                F.append(Finding("error", where, "the rollout marker is dated in the future"))
        except (KeyError, ValueError, TypeError, AttributeError):
            pass
        if not m.get("serving_config_sha256") or not m.get("code_commit") or m.get("started_by") != "nflpred predict start-rollout":
            F.append(Finding("error", where, "the rollout marker does not name its config hash, its code commit and the command that wrote it"))

    # ---- armed slates (D15): fixed strictly before the earliest cutoff, judged from the ledger alone
    for a in (e for e in entries if e["kind"] == rollout.KIND_ARMED):
        where = f"{role}#{a['seq']}"
        m = rollout.marker(entries, upto_seq=a["seq"])
        if m is None:
            F.append(Finding("error", where, "a slate is armed with no valid rollout marker before it"))
        try:
            rec = utc(a["recorded_at"])
            rows = a["games"]
            earliest = min(utc(g["final_cutoff_utc"]) for g in rows)
            declared = utc(a["earliest_cutoff_utc"])
            bad_cut = [g["game_id"] for g in rows if utc(g["final_cutoff_utc"]) != utc(g["kickoff_utc"]) - mins]
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            F.append(Finding("error", where, f"slate record is malformed: {exc}"))
            continue
        if a.get("action") not in rollout.ACTIONS or not rows or a.get("written_by") != "nflpred predict arm-slate":
            F.append(Finding("error", where, "the slate record is not an arm/disarm entry written by the arm-slate command"))
        if bad_cut or declared != earliest:
            F.append(Finding("error", where, f"the cutoffs in the slate record are not kickoff minus the final-cutoff minutes {bad_cut[:3]}"))
        if rec >= earliest:
            F.append(Finding("error", where, f"the slate was {a.get('action')}ed at {iso(rec)}, at or after its earliest final cutoff {iso(earliest)}: "
                                             "an expectation created or removed after its window opened counts for nothing"))
        if m is not None and rec < utc(m["activated_at"]):
            F.append(Finding("error", where, "the slate was armed before the rollout marker"))
        if rec > now:
            F.append(Finding("error", where, "the slate record is dated in the future"))
        if a.get("action") == "disarm":
            for g in rows:
                if rollout.armed_by(entries, g["game_id"], g["kickoff_utc"], utc(g["final_cutoff_utc"]), upto_seq=a["seq"]) is None:
                    F.append(Finding("error", where, f"{g['game_id']} is disarmed but was not armed"))
                    break

    # ---- official entries only in expected windows
    for e in (x for x in entries if x["kind"] == "prediction" and x["prediction"]["status"] == "official"):
        kick = e["prediction"]["kickoff_utc"]
        cls = rollout.classify(entries, e["game_id"], kick, utc(kick) - mins, upto_seq=e["seq"])
        if cls != rollout.EXPECTED:
            F.append(Finding("error", f"{role}#{e['seq']}", f"official entry for {e['game_id']} in a held window ({rollout.EXPLAIN[cls]}): "
                                                            "official entries exist only in expected, armed windows"))

    # ---- the closures: only EXPECTED windows may be recorded as missed
    official = {(e["game_id"], e["prediction"]["kickoff_utc"]) for e in entries if e["kind"] == "prediction" and e["prediction"]["status"] == "official"}
    seen: set[tuple[str, str]] = set()
    for e in entries:
        if e["kind"] != "window_closed":
            continue
        where = f"{role}#{e['seq']}"
        key = (e.get("game_id"), e.get("kickoff_utc"))
        if key in seen:
            F.append(Finding("error", where, f"the window of {key[0]} is recorded as closed twice"))
        seen.add(key)
        try:
            kickoff, rec, cutoff = utc(e["kickoff_utc"]), utc(e["recorded_at"]), utc(e["final_cutoff_utc"])
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            F.append(Finding("error", where, f"window record is malformed: {exc}"))
            continue
        if e.get("outcome") != "no_official_entry" or e.get("closed_by") != "nflpred predict close-windows":
            F.append(Finding("error", where, "window record is not a 'no official entry' closure written by the close-windows command"))
        if rec < kickoff:
            F.append(Finding("error", where, f"window of {e['game_id']} recorded at {iso(rec)}, before its kickoff {iso(kickoff)}"))
        if cutoff != kickoff - mins:
            F.append(Finding("error", where, "the final cutoff in the window record is not kickoff minus the final-cutoff minutes"))
        if began is not None and kickoff <= began:
            F.append(Finding("error", where, f"{e['game_id']} kicked off before this ledger began: it never had a window here"))
        if key in official:
            F.append(Finding("error", where, f"{e['game_id']} is recorded as closed with no official entry, but this ledger holds an official entry for it"))
        before = [x for x in entries if x["kind"] == "prediction" and x["game_id"] == e["game_id"] and x["seq"] < e["seq"]]
        after = [x for x in entries if x["kind"] == "prediction" and x["game_id"] == e["game_id"] and x["seq"] > e["seq"]
                 and x["prediction"]["kickoff_utc"] == e["kickoff_utc"]]
        if after:
            F.append(Finding("error", where, f"{len(after)} prediction(s) were recorded for {e['game_id']} AFTER its window was closed (seq {[x['seq'] for x in after]})"))
        if (e.get("n_entries_for_game"), e.get("last_entry_seq")) != (len(before), before[-1]["seq"] if before else None) \
                or e.get("n_entries_in_window") != sum(utc(x["prediction"]["issued_at"]) >= cutoff for x in before):
            F.append(Finding("error", where, "the entry counts in the window record do not match the ledger entries that precede it"))
        if e.get("reason") != "no_official_entry_issued" or e.get("official_enabled") is not True:
            F.append(Finding("error", where, "a window record that says official issuance was held (or not enabled): a held window is never recorded as missed (D15)"))
        cls = rollout.classify(entries, e["game_id"], e["kickoff_utc"], cutoff, upto_seq=e["seq"])
        if cls != rollout.EXPECTED:
            F.append(Finding("error", where, f"{e['game_id']} is recorded as a MISSED window but it was a held window ({rollout.EXPLAIN[cls]}): "
                                             "only an expected, armed window can be missed (D15)"))
        else:
            mk, ar = rollout.marker(entries, upto_seq=e["seq"]), rollout.armed_by(entries, e["game_id"], e["kickoff_utc"], cutoff, upto_seq=e["seq"])
            if e.get("expected_window") != {"rollout_seq": mk["seq"], "armed_seq": ar["seq"]}:
                F.append(Finding("error", where, "the window record does not point at the rollout marker and the arming entry that make it an expected window"))

    # ---- windows that kicked off with no official entry and no closure: held (intentional) or expected-and-unrecorded
    known: dict[str, str] = {}
    for e in entries:
        if e["kind"] == "prediction":
            known[e["game_id"]] = e["prediction"]["kickoff_utc"]
    if schedule is not None and began is not None:
        for r in windows.due_games(schedule, began, now).itertuples(index=False):
            known.setdefault(r.game_id, iso(utc(pd.Timestamp(r.kickoff_utc).to_pydatetime())))
        sk = {r.game_id: iso(utc(pd.Timestamp(r.kickoff_utc).to_pydatetime())) for r in schedule.itertuples(index=False)}
        known = {g: (sk.get(g) or k) for g, k in known.items()}              # the schedule's kickoff wins over the one an old entry carried
    held: dict[str, list[str]] = {}
    expected_unrecorded: list[str] = []
    for g, k in sorted(known.items()):
        if utc(k) > now or (g, k) in official or (g, k) in seen or (began is not None and utc(k) <= began):
            continue
        cls = rollout.classify(entries, g, k, utc(k) - mins)
        (held.setdefault(cls, []) if rollout.is_held(cls) else expected_unrecorded).append(g)
    for cls, ids in held.items():
        F.append(Finding("info", role, f"{len(ids)} held window(s), intentional and never recorded as missed ({rollout.EXPLAIN[cls]}): "
                                       f"{', '.join(ids[:6])}{' ...' if len(ids) > 6 else ''}"))
    if expected_unrecorded:
        F.append(Finding("error" if official_enabled else "warn", role,
                         f"{len(expected_unrecorded)} EXPECTED production window(s) ended with no official entry and no recorded closure (run `nflpred predict close-windows`): "
                         f"{', '.join(expected_unrecorded[:6])}{' ...' if len(expected_unrecorded) > 6 else ''}"))
    mk = rollout.marker(entries)
    F.append(Finding("info", role, f"rollout: {'active since ' + str(mk['activated_at']) + f', {len(rollout.armed_windows(entries))} window(s) armed' if mk else 'official issuance has never been activated in this ledger (no rollout marker)'}"))
    F.append(Finding("info", role, f"{sum(e['kind'] == 'window_closed' for e in entries)} expected window(s) recorded as missed"))


def marker_config_problems(m: dict, repo_root: Path) -> list[Finding]:
    """Check the marker against git: the commit it names must exist, hold a config/serving.toml with exactly the recorded sha256 and official_enabled = true, and
    must not be newer than the activation time. (A marker that names a config that never existed is forged.) Unverifiable => a warning, never silence."""
    import hashlib
    import tomllib
    where = "rollout marker"
    commit = m.get("code_commit", "")
    try:
        if subprocess.run(["git", "rev-parse", "--git-dir"], cwd=repo_root, capture_output=True, timeout=60).returncode != 0:
            return [Finding("warn", where, "this is not a git checkout: the marker's config and commit could not be verified")]
        blob = subprocess.run(["git", "show", f"{commit}:config/serving.toml"], cwd=repo_root, capture_output=True, timeout=60)
        when = subprocess.run(["git", "show", "-s", "--format=%ct", commit], cwd=repo_root, capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return [Finding("warn", where, "git is not available: the marker's config and commit could not be verified")]
    if blob.returncode != 0 or when.returncode != 0:
        return [Finding("error", where, f"commit {commit!r} named by the rollout marker does not exist or has no config/serving.toml")]
    out: list[Finding] = []
    if hashlib.sha256(blob.stdout).hexdigest() != m.get("serving_config_sha256"):
        out.append(Finding("error", where, "config/serving.toml at the marker's commit does not match the sha256 recorded in the marker"))
    try:
        if tomllib.loads(blob.stdout.decode()).get("issuance", {}).get("official_enabled") is not True:
            out.append(Finding("error", where, "config/serving.toml at the marker's commit does not have official_enabled = true"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError):
        out.append(Finding("error", where, "config/serving.toml at the marker's commit cannot be read"))
    try:
        if datetime.fromtimestamp(int(when.stdout.strip()), timezone.utc) > utc(m["activated_at"]) + timedelta(seconds=2):
            out.append(Finding("error", where, "the commit named by the rollout marker is newer than the marker itself"))
    except (ValueError, KeyError, TypeError):
        out.append(Finding("error", where, "the commit time or the activation time of the marker cannot be read"))
    return out


def audit_role(policy: lg.LedgerPolicy, path: Path, models_dir: Path, horizon_dir: Path, manifests: SnapshotStore, repo_root: Path,
               *, serving_official_enabled: bool | None = None, now=None, schedule: pd.DataFrame | None = None) -> tuple[list[Finding], list[dict]]:
    F: list[Finding] = []
    role = policy.role
    try:
        entries = lg.read_entries(path, role)
    except lg.LedgerError as e:
        return [Finding("error", role, f"chain: {e}")], []
    F.append(Finding("info", role, f"{len(entries)} entries, hash chain intact"))
    state, detail = _committed_prefix(path, repo_root)
    F.append(Finding({"ok": "info", "new": "info", "unknown": "warn", "diverged": "error"}[state], role, f"git: {detail}"))
    arts: dict[str, ModelArtifact] = {}
    seen_official: dict[str, int] = {}
    n_legacy = 0
    for e in entries:
        where = f"{role}#{e['seq']}"
        if e["kind"] == "registration":
            try:
                art = registry.load_artifact(models_dir, e["model_id"])
                sha = lg.file_sha256(registry.artifact_path(models_dir, e["model_id"]))
            except (ArtifactError, OSError) as ex:
                F.append(Finding("error", where, f"artifact {e['model_id']}: {ex}"))
                continue
            arts[e["model_id"]] = art
            if sha != e["artifact_sha256"]:
                F.append(Finding("error", where, "the artifact file differs from the SHA-256 recorded at registration"))
            if art.params_hash() != e["params_hash"] or art.model_name != e["model_name"]:
                F.append(Finding("error", where, "artifact parameters or name differ from the registration"))
            if art.model_name not in policy.allowed_model_names:
                F.append(Finding("error", where, f"{art.model_name!r} is not a {role} model in config/serving.toml"))
            last = int(art.train["last_season"])
            if last >= int(e["target_season"]) or max(art.train_seasons) >= int(e["target_season"]):
                F.append(Finding("error", where, "the artifact was trained on a season at or after its target season"))
            if not utc(art.train["max_known_at"]) < utc(art.created_at) <= utc(e["registered_at"]):
                F.append(Finding("error", where, "training results / artifact creation / registration are out of order"))
            continue
        if e["kind"] in ("window_closed", rollout.KIND_MARKER, rollout.KIND_ARMED):
            continue                                 # checked as a whole by audit_windows below
        if e["kind"] != "prediction":
            F.append(Finding("error", where, f"unknown entry kind {e['kind']!r}"))
            continue
        # ---- prediction
        if not any(r["model_id"] == e["prediction"]["model_id"] and r["seq"] < e["seq"] for r in entries if r["kind"] == "registration"):
            F.append(Finding("error", where, "prediction made by a model that was not registered earlier in this ledger"))
            continue
        art = arts.get(e["prediction"]["model_id"])
        if art is None:
            F.append(Finding("error", where, "its artifact could not be loaded"))
            continue
        try:
            pred = OfficialPrediction.from_dict(e["prediction"])
        except ContractError as ex:
            F.append(Finding("error", where, f"prediction record: {ex}"))
            continue
        ex = e["input_extract"]
        if pred.role != role:
            F.append(Finding("error", where, f"role {pred.role} in the {role} ledger"))
        if abs((utc(e["written_at"]) - pred.issued_at).total_seconds()) > policy.write_tolerance_seconds:
            F.append(Finding("error", where, "written_at is not within the write tolerance of issued_at (backdated or forward-dated)"))
        if utc(e["written_at"]) >= pred.kickoff_utc:
            F.append(Finding("error", where, "written at or after kickoff"))
        try:
            again = lg.recompute(art, ex, pred, policy.final_minutes_before_kickoff, horizon_basis=e.get("data_horizon_basis", horizon.BASIS_LATEST_FETCH))
            if again.prediction is None or again.prediction.prediction_id != pred.prediction_id:
                F.append(Finding("error", where, "the prediction does not rebuild identically from its stored extract and the registered artifact"))
        except Exception as exc:                     # noqa: BLE001 - any failure to rebuild is itself the finding
            F.append(Finding("error", where, f"rebuild failed: {type(exc).__name__}: {exc}"))
        o = e["outputs"]
        if (o["p_home_win"], o["margin_mean"], o["margin_sd"]) != (pred.p_home_win, pred.margin_mean, pred.margin_sd):
            F.append(Finding("error", where, "outputs differ from the prediction record"))
        if e["provenance_summary"] != provenance_summary(ex):
            F.append(Finding("error", where, "provenance summary differs from the extract"))
        times = _known_times(ex)
        as_of = utc(ex["as_of"])
        for name, k in times:
            if k is not None and not utc(k) < as_of:
                F.append(Finding("error", where, f"input {name} was known at {k}, not strictly before as_of {iso(as_of)}"))
        known = [utc(k) for _, k in times if k]
        if (max(known) if known else None) != (utc(ex["max_input_known_at"]) if ex["max_input_known_at"] else None):
            F.append(Finding("error", where, "max_input_known_at is not the latest of the records' known_at"))
        n_legacy += int(legacy_extract(ex))
        problem = estimated_bound_problem(ex, as_of)
        if problem is not None:
            F.append(Finding("error", where, f"estimated availability is not bounded before as_of: {problem}"))
        if pred.status == "official":
            if legacy_extract(ex):
                F.append(Finding("error", where, "official entry with a version 1 input extract: no availability bounds for estimated records (D12)"))
            bad = [s for s in ("home", "away") if ex["elo"][s]["basis"] not in prov.ALLOWED_OFFICIAL]
            if (bad or not ex["bases_allowed"] or not ex["schedule_witnessed"] or ex["games_ahead"] != {"home": 0, "away": 0}
                    or ex["indoor"].get("n_disallowed_basis", 0) or (ex.get("ratings") and not ex["ratings"]["provenance"]["bases_allowed"])):
                F.append(Finding("error", where, "official entry whose inputs do not meet the official rule"))
            if seen_official.get(pred.game_id) is not None:
                F.append(Finding("error", where, f"second official entry for {pred.game_id}"))
            seen_official[pred.game_id] = e["seq"]
        elif pred.game_id in seen_official:
            F.append(Finding("error", where, f"provisional entry after the official one for {pred.game_id}"))
        try:
            doc = horizon.load(horizon_dir, manifests, pred.data_snapshot_id)
        except (horizon.HorizonError, SnapshotError, OSError, json.JSONDecodeError) as exc:
            F.append(Finding("error", where, f"horizon file for {pred.data_snapshot_id}: {exc}"))
        else:
            if doc is None:
                F.append(Finding("error", where, f"no durable horizon file for {pred.data_snapshot_id}"))
            elif utc(doc["data_horizon"]) != pred.data_horizon or utc(doc["snapshot_created_at"]) != pred.snapshot_created_at:
                F.append(Finding("error", where, "data_horizon / snapshot_created_at differ from the snapshot's horizon file"))
            else:
                recorded = e.get("data_horizon_basis", horizon.BASIS_LATEST_FETCH)
                if recorded != horizon.basis_of(doc):
                    F.append(Finding("error", where, f"the entry records horizon basis {recorded!r} but the snapshot's horizon file is {horizon.basis_of(doc)!r}"))
                if pred.status == "official" and horizon.basis_of(doc) != horizon.BASIS_ALL_VERIFIED:
                    F.append(Finding("error", where, "official entry on a snapshot whose horizon is not verified for every source"))
        if pred.witness_snapshot_id:
            try:
                w = manifests.load(pred.witness_snapshot_id)
                if not utc(w.created_at) < pred.as_of:
                    F.append(Finding("error", where, "the schedule witness snapshot was not completed before as_of"))
            except SnapshotError as exc:
                F.append(Finding("error", where, f"witness snapshot: {exc}"))
    n_pred = sum(e["kind"] == "prediction" for e in entries)
    n_off = sum(e["kind"] == "prediction" and e["prediction"]["status"] == "official" for e in entries)
    F.append(Finding("info", role, f"{n_pred} predictions ({n_off} official, {n_pred - n_off} provisional), "
                                   f"{sum(e['kind'] == 'registration' for e in entries)} registrations"))
    audit_windows(F, role, entries, policy, utc(now) if now is not None else datetime.now(timezone.utc), serving_official_enabled, schedule)
    first_marker = next((e for e in entries if e["kind"] == rollout.KIND_MARKER), None)
    if first_marker is not None:
        F.extend(marker_config_problems(first_marker, repo_root))
    if n_legacy:
        F.append(Finding("info", role, f"{n_legacy} entries carry a version 1 input extract (written before decision D12): provisional only, no availability bounds recorded"))
    if serving_official_enabled is False and n_off:
        F.append(Finding("warn", role, "official entries exist while official_enabled is false (they predate a hold or were enabled earlier)"))
    return F, entries


def audit_cross(primary: list[dict], shadow: list[dict]) -> list[Finding]:
    F = []
    pm = {e["model_id"] for e in primary if e["kind"] == "registration"}
    sm = {e["model_id"] for e in shadow if e["kind"] == "registration"}
    if pm & sm:
        F.append(Finding("error", "cross", f"model(s) registered in both ledgers: {sorted(pm & sm)}"))
    pp = {e["prediction"]["prediction_id"] for e in primary if e["kind"] == "prediction"}
    sp = {e["prediction"]["prediction_id"] for e in shadow if e["kind"] == "prediction"}
    if pp & sp:
        F.append(Finding("error", "cross", "a prediction id appears in both ledgers"))
    if any(e["kind"] == "prediction" and e["prediction"]["role"] != "primary" for e in primary) or \
            any(e["kind"] == "prediction" and e["prediction"]["role"] != "shadow" for e in shadow):
        F.append(Finding("error", "cross", "an entry carries the other ledger's role"))
    mp, ms = rollout.marker(primary), rollout.marker(shadow)
    if (mp is None) != (ms is None):
        F.append(Finding("error", "cross", "the rollout is active in one ledger only: the marker is written to both roles (re-run start-rollout to complete it)"))
    if rollout.armed_windows(primary) != rollout.armed_windows(shadow):
        F.append(Finding("error", "cross", "the two ledgers do not arm the same windows: arming is written to both roles (re-run arm-slate to complete it)"))
    return F


def schedule_drift(entries: list[dict], current_dim_game: pd.DataFrame) -> list[Finding]:
    """Information only: games whose schedule facts in a LATER snapshot differ from what the entry used (e.g. a moved kickoff)."""
    ids = sorted({e["game_id"] for e in entries if e["kind"] == "prediction"})
    cur = prov.schedule_witness(current_dim_game, None, ids)["schedule_hash"]
    out = []
    for e in entries:
        if e["kind"] == "prediction" and e["game_id"] in cur.index and cur.loc[e["game_id"]] != e["input_extract"]["schedule_hash"]:
            out.append(Finding("info", f"{e['role']}#{e['seq']}", f"schedule_changed_after_issue: {e['game_id']}"))
    return out
