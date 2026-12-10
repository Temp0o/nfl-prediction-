"""The data horizon (decision D9-B), on synthetic snapshots: how current the data are is kept apart from when any record became available.

`data_horizon` is the EARLIEST per-source verification time. Only a download, a re-download of identical bytes or a strong (ETag) unchanged
confirmation of the very copy in the snapshot, made no later than the snapshot, extends a source's verification. Nothing here produces a known_at."""
import json
from pathlib import Path

import pandas as pd
import pytest

from nflpred.data.snapshot import SnapshotStore
from nflpred.serving import horizon as H
from nflpred.serving import snapshot as snap

T0 = pd.Timestamp("2026-12-10T10:00:00Z")
MIN = pd.Timedelta(minutes=1)
NOW = (T0 + pd.Timedelta(hours=9)).to_pydatetime()
CREATED = T0 + pd.Timedelta(hours=6)
KEYS = ("raw/a.csv", "raw/b.csv", "raw/c.csv")


def iso(t):
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def shaof(key):
    return (key[-5] * 64)[:64]


def build(tmp_path, fetched, checks=(), created=CREATED, kinds=None, raw_sha=None):
    """A snapshot (manifest created_at forced to `created`) of three raw files, their sidecars and a source-check log. `fetched` = {key: time}."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    store = SnapshotStore(tmp_path / "store", tmp_path / "manifests")
    f = tmp_path / "t.csv"
    f.write_text("x\n1\n")
    raw = raw_sha or {k: shaof(k) for k in KEYS}
    s = store.create({"t.csv": f}, note="synthetic", source={"kind": "test", "raw_sha256": raw})
    m = store._manifest(s.id)
    doc = json.loads(m.read_text())
    doc["created_at"] = iso(created)
    m.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    rd = tmp_path / "raw"
    for k, t in fetched.items():
        p = rd / (k + ".meta.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"sha256": raw[k], "fetched_at": iso(t), "fetch_kind": (kinds or {}).get(k, "initial_load")}))
    lines = [json.dumps({"at": iso(c["at"]), "key": c["key"], "result": c.get("result", "unchanged"), "method": c.get("method", "etag"),
                         "sha256": c.get("sha256", raw[c["key"]])}) for c in checks]
    (rd / "_source_checks.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""))
    return store, s.id, rd


def derive(tmp_path, fetched, checks=(), **kw):
    store, sid, rd = build(tmp_path, fetched, checks, **kw)
    return store, sid, rd, H.derive(store, sid, rd, derived_at=NOW)


ALL_OLD = {k: T0 for k in KEYS}


def test_with_no_confirmations_the_horizon_is_the_earliest_fetch_and_the_latest_is_informational(tmp_path):
    fetched = {KEYS[0]: T0, KEYS[1]: T0 + 30 * MIN, KEYS[2]: T0 + 90 * MIN}
    _, _, _, d = derive(tmp_path, fetched)
    assert d["version"] == 2 and d["horizon_basis"] == H.BASIS_ALL_VERIFIED
    assert pd.Timestamp(d["data_horizon"]) == T0 and pd.Timestamp(d["latest_fetch"]) == T0 + 90 * MIN
    assert d["n_fetch_only"] == 3 and d["n_confirmed_after_fetch"] == 0


def test_a_partial_refresh_cannot_vouch_for_the_sources_it_did_not_check(tmp_path):
    """One file is re-downloaded just before the cutoff; the other two were last looked at hours earlier. A maximum would claim the whole snapshot
    is current at the cutoff; the minimum correctly stays at the old time."""
    cutoff = T0 + pd.Timedelta(hours=5)
    fetched = {KEYS[0]: T0, KEYS[1]: T0, KEYS[2]: cutoff + 5 * MIN}
    _, _, _, d = derive(tmp_path, fetched)
    assert pd.Timestamp(d["data_horizon"]) == T0 < cutoff < pd.Timestamp(d["latest_fetch"])


def test_a_full_sweep_of_strong_unchanged_confirmations_advances_the_horizon_without_touching_the_fetch_record(tmp_path):
    cutoff = T0 + pd.Timedelta(hours=5)
    sweep = [{"at": cutoff + (i + 1) * MIN, "key": k} for i, k in enumerate(KEYS)]
    store, sid, rd, d = derive(tmp_path, ALL_OLD, sweep, kinds={k: "initial_load" for k in KEYS})
    assert pd.Timestamp(d["data_horizon"]) == cutoff + 1 * MIN > cutoff            # the OLDEST confirmation: every source was checked at or after it
    assert pd.Timestamp(d["latest_fetch"]) == T0 and d["n_confirmed_after_fetch"] == 3
    for k, v in d["raw"].items():
        assert v["verified_by"] == "unchanged_confirmation" and v["fetch_kind"] == "initial_load" and v["fetched_at"] == iso(T0)
        assert json.loads((rd / (k + ".meta.json")).read_text())["fetch_kind"] == "initial_load"      # the first-copy label is never rewritten


def test_one_source_left_out_of_the_sweep_holds_the_horizon_back(tmp_path):
    cutoff = T0 + pd.Timedelta(hours=5)
    sweep = [{"at": cutoff + MIN, "key": KEYS[0]}, {"at": cutoff + 2 * MIN, "key": KEYS[1]}]            # KEYS[2] was not checked
    _, _, _, d = derive(tmp_path, ALL_OLD, sweep)
    assert pd.Timestamp(d["data_horizon"]) == T0 < cutoff and d["raw"][KEYS[2]]["verified_by"] == "fetch"


def test_the_weaker_last_modified_method_is_recorded_but_never_extends_the_horizon(tmp_path):
    cutoff = T0 + pd.Timedelta(hours=5)
    sweep = [{"at": cutoff + MIN, "key": k, "method": "last_modified+length"} for k in KEYS]
    _, _, _, d = derive(tmp_path, ALL_OLD, sweep)
    assert pd.Timestamp(d["data_horizon"]) == T0 and d["n_confirmed_after_fetch"] == 0


def test_a_confirmation_of_a_different_copy_cannot_vouch_for_this_one(tmp_path):
    """A later version of the file was confirmed; the snapshot holds the earlier bytes. The confirmation names another sha256, so it is ignored."""
    cutoff = T0 + pd.Timedelta(hours=5)
    sweep = [{"at": cutoff + MIN, "key": k, "sha256": "e" * 64} for k in KEYS]
    _, _, _, d = derive(tmp_path, ALL_OLD, sweep)
    assert pd.Timestamp(d["data_horizon"]) == T0


def test_a_confirmation_made_after_the_snapshot_was_created_cannot_vouch_for_it(tmp_path):
    late = [{"at": CREATED + MIN, "key": k} for k in KEYS]
    _, _, _, d = derive(tmp_path, ALL_OLD, late)
    assert pd.Timestamp(d["data_horizon"]) == T0 and d["n_confirmed_after_fetch"] == 0


def test_same_content_and_downloaded_results_count_and_absent_or_error_results_do_not(tmp_path):
    cutoff = T0 + pd.Timedelta(hours=5)
    checks = [{"at": cutoff + MIN, "key": KEYS[0], "result": "same_content", "method": "content_hash"},
              {"at": cutoff + MIN, "key": KEYS[1], "result": "downloaded", "method": "download"},
              {"at": cutoff + MIN, "key": KEYS[2], "result": "error", "method": "etag"}]
    _, _, _, d = derive(tmp_path, ALL_OLD, checks)
    assert d["raw"][KEYS[0]]["verified_by"] == "identical_redownload" and d["raw"][KEYS[1]]["verified_by"] == "identical_redownload"
    assert d["raw"][KEYS[2]]["verified_by"] == "fetch" and pd.Timestamp(d["data_horizon"]) == T0


def test_a_missing_or_damaged_check_log_confirms_nothing(tmp_path):
    store, sid, rd = build(tmp_path, ALL_OLD)
    (rd / "_source_checks.jsonl").write_text("not json\n{\"at\": \"2026-12-10T16:00:00Z\"}\n")
    assert H.derive(store, sid, rd, derived_at=NOW)["n_confirmed_after_fetch"] == 0
    (rd / "_source_checks.jsonl").unlink()
    assert H.derive(store, sid, rd, derived_at=NOW)["n_confirmed_after_fetch"] == 0


def test_a_source_replaced_since_the_snapshot_is_refused_even_if_a_confirmation_names_the_old_hash(tmp_path):
    store, sid, rd = build(tmp_path, ALL_OLD, [{"at": T0 + 5 * MIN, "key": KEYS[0]}])
    side = rd / (KEYS[0] + ".meta.json")
    m = json.loads(side.read_text())
    m["sha256"] = "0" * 64
    side.write_text(json.dumps(m))
    with pytest.raises(H.HorizonError, match="replaced"):
        H.derive(store, sid, rd, derived_at=NOW)


def test_a_version_2_file_that_was_edited_or_made_inconsistent_is_refused(tmp_path):
    store, sid, rd, d = derive(tmp_path, ALL_OLD, [{"at": T0 + 5 * MIN, "key": k} for k in KEYS])
    H.verify(d, store, sid)
    forged = dict(d, data_horizon=iso(T0 + pd.Timedelta(hours=5)))                         # claim a fresher horizon without re-hashing
    with pytest.raises(H.HorizonError, match="content hash"):
        H.verify(forged, store, sid)
    forged["content_hash"] = H._content_hash(forged)                                       # re-hash: the horizon is no longer the minimum
    with pytest.raises(H.HorizonError, match="inconsistent"):
        H.verify(forged, store, sid)
    later = json.loads(json.dumps(d))
    later["raw"][KEYS[0]]["verified_current_at"] = iso(CREATED + MIN)                      # verified after the snapshot existed
    later["content_hash"] = H._content_hash(later)
    with pytest.raises(H.HorizonError, match="inconsistent"):
        H.verify(later, store, sid)
    early = json.loads(json.dumps(d))
    early["raw"][KEYS[0]]["verified_current_at"] = iso(T0 - MIN)                           # verified before its own fetch
    early["content_hash"] = H._content_hash(early)
    with pytest.raises(H.HorizonError, match="inconsistent"):
        H.verify(early, store, sid)


def test_a_version_1_file_is_still_readable_but_is_labelled_latest_fetch(tmp_path):
    """The legacy file format (data_horizon = the latest fetch): readable, verified against the manifest, never `all_sources_verified`."""
    store, sid, rd = build(tmp_path, {KEYS[0]: T0, KEYS[1]: T0 + 30 * MIN, KEYS[2]: T0 + 90 * MIN})
    raw = {k: shaof(k) for k in KEYS}
    v1 = {"version": 1, "snapshot_id": sid, "snapshot_created_at": iso(CREATED), "data_horizon": iso(T0 + 90 * MIN),
          "raw_manifest_hash": H.stable_hash(raw, 16), "n_raw_files": 3,
          "raw": {k: {"sha256": raw[k], "fetched_at": iso(t), "fetch_kind": "initial_load"} for k, t in zip(KEYS, (T0, T0 + 30 * MIN, T0 + 90 * MIN))},
          "derived_at": iso(NOW), "note": "legacy"}
    v1["content_hash"] = H._content_hash(v1)
    hd = tmp_path / "hz"
    hd.mkdir()
    H.horizon_path(hd, sid).write_text(json.dumps(v1))
    doc = H.load(hd, store, sid)
    assert H.basis_of(doc) == H.BASIS_LATEST_FETCH
    info = snap.read_snapshot_info(store, sid, rd, hd, now=NOW)
    assert info.horizon_basis == H.BASIS_LATEST_FETCH and not info.horizon_verified and info.data_horizon == T0 + 90 * MIN
    forged = dict(v1, data_horizon=iso(CREATED))
    forged["content_hash"] = H._content_hash(forged)
    with pytest.raises(H.HorizonError, match="inconsistent"):
        H.verify(forged, store, sid)


def test_a_new_snapshot_info_is_verified_and_the_horizon_cannot_exceed_the_snapshot(tmp_path):
    store, sid, rd = build(tmp_path, ALL_OLD, [{"at": T0 + 5 * MIN, "key": k} for k in KEYS])
    info = snap.read_snapshot_info(store, sid, rd, tmp_path / "hz", now=NOW)
    assert info.horizon_verified and info.data_horizon == T0 + 5 * MIN and info.latest_fetch == T0 and info.data_horizon <= info.created_at
    store2, sid2, rd2 = build(tmp_path / "late", {k: CREATED + MIN for k in KEYS})            # fetched after the manifest says it was created
    with pytest.raises(H.HorizonError, match="after the snapshot"):
        H.derive(store2, sid2, rd2, derived_at=NOW)


def test_confirmations_never_produce_a_known_at():
    """The availability side of the code (where a record's known_at comes from) neither imports the serving horizon nor reads the source-check
    log: an unchanged confirmation or a first copy cannot date any record."""
    import ast
    root = Path(__file__).resolve().parents[1] / "nflpred" / "features"
    for p in sorted(root.glob("*.py")):
        tree = ast.parse(p.read_text())
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not any("serving" in n or n.endswith("horizon") for n in names), f"{p.name} imports {names}"
        assert "_source_checks" not in p.read_text(), p.name
