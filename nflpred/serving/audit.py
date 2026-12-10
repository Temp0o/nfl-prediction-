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
from pathlib import Path

import pandas as pd

from ..data.snapshot import SnapshotError, SnapshotStore
from ..features import provenance as prov
from ..predictions.artifact import ArtifactError, ModelArtifact
from ..predictions.engine import provenance_summary
from ..predictions.types import ContractError, OfficialPrediction, iso, utc
from . import horizon
from . import ledger as lg
from . import registry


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


def audit_role(policy: lg.LedgerPolicy, path: Path, models_dir: Path, horizon_dir: Path, manifests: SnapshotStore, repo_root: Path,
               *, serving_official_enabled: bool | None = None) -> tuple[list[Finding], list[dict]]:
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
        if pred.status == "official":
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
