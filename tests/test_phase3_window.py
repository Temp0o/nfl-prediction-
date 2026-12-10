"""The window snapshot (item 5 of the G2b review): a quiet sweep must still yield a NEW snapshot completed after the cutoff, made of the unchanged Phase 1
tables plus a stamp, whose horizon is the oldest per-source verification."""
import dataclasses
import json

import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.settings import load_data_cfg
from nflpred.data.snapshot import SnapshotStore
from nflpred.serving import horizon as H
from nflpred.serving import snapshot as snap
from nflpred.serving import window as W

PAST = pd.Timestamp("2026-01-05T10:00:00Z")           # real snapshot creation time is "now" (2026-12), so every claimed fetch/check time sits well before it
MIN = pd.Timedelta(minutes=1)
KEYS = ("raw/a.csv", "raw/b.csv")


def iso(t):
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@pytest.fixture
def world(tmp_path):
    store = SnapshotStore(tmp_path / "store", tmp_path / "manifests")
    tables = tmp_path / "tables"
    tables.mkdir()
    files = {}
    for n in ("core/dim_game.csv.gz", "core/team_game.csv.gz"):
        f = tables / n.split("/")[1]
        f.write_text(f"{n}\n1\n")
        files[n] = f
    raw = {k: (k[-5] * 64) for k in KEYS}
    rd = tmp_path / "raw"
    for k, sha in raw.items():
        side = rd / (k + ".meta.json")
        side.parent.mkdir(parents=True, exist_ok=True)
        side.write_text(json.dumps({"sha256": sha, "fetched_at": iso(PAST), "fetch_kind": "initial_load"}))
    checks = rd / "_source_checks.jsonl"
    checks.write_text("\n".join(json.dumps({"at": iso(PAST + (i + 5) * MIN), "key": k, "result": "unchanged", "method": "etag", "sha256": raw[k]})
                                for i, k in enumerate(KEYS)) + "\n")
    return store, files, raw, rd, checks, tmp_path


def make(world, now, note="w"):
    store, files, raw, rd, checks, tmp = world
    return W.create_window_snapshot(store, files, raw_manifest=raw, checks_path=checks, base_source={"validation_report": "r"}, note=note,
                                    stage_dir=tmp / "stage", now=now.to_pydatetime())


def test_a_plain_snapshot_of_unchanged_tables_is_the_old_snapshot(world):
    """The problem the window snapshot solves: content addressing returns the existing snapshot, with its old creation time."""
    store, files, raw, rd, checks, tmp = world
    a = store.create(files, note="first", source={"kind": "phase1_processed"})
    b = store.create(files, note="second", source={"kind": "phase1_processed"})
    assert a.id == b.id and a.created_at == b.created_at


def test_each_window_gets_its_own_snapshot_over_the_same_unchanged_table_blobs(world):
    store = world[0]
    s1, s2 = make(world, PAST + 60 * MIN), make(world, PAST + 61 * MIN)
    assert s1.id != s2.id and W.is_window_snapshot(s1) and W.is_window_snapshot(s2)
    assert {n: e["sha256"] for n, e in s1.files.items() if n != W.STAMP_NAME} == {n: e["sha256"] for n, e in s2.files.items() if n != W.STAMP_NAME}
    assert s1.files[W.STAMP_NAME]["sha256"] != s2.files[W.STAMP_NAME]["sha256"]
    assert store.verify(s1.id) == [] and store.verify(s2.id) == []
    assert pd.Timestamp(s2.created_at) >= pd.Timestamp(s1.created_at)
    assert s1.source["kind"] == "phase1_processed" and s1.source["raw_sha256"] == world[2]               # witness-eligible, hashes recorded for the horizon
    stamp = json.loads(store.path(s1.id, W.STAMP_NAME).read_text())
    assert pd.Timestamp(stamp["stamped_at"]) <= pd.Timestamp(s1.created_at) and stamp["n_raw_files"] == 2
    assert stamp["source_checks"]["lines"] == 2


def test_the_stamp_dates_the_snapshot_and_carries_no_record_level_information(world):
    store = world[0]
    s = make(world, PAST + 60 * MIN)
    stamp = json.loads(store.path(s.id, W.STAMP_NAME).read_text())
    assert set(stamp) == {"version", "purpose", "stamped_at", "n_raw_files", "raw_manifest_hash", "source_checks"}
    assert "known_at" not in json.dumps(stamp) and "available" not in json.dumps(stamp).replace("per-record availability information", "")


def test_the_window_snapshots_horizon_is_the_oldest_source_verification_and_is_verified(world):
    store, files, raw, rd, checks, tmp = world
    s = make(world, PAST + 60 * MIN)
    info = snap.read_snapshot_info(store, s.id, rd, tmp / "hz", now=PAST.to_pydatetime())
    assert info.horizon_verified and info.horizon_basis == H.BASIS_ALL_VERIFIED
    assert info.data_horizon == PAST + 5 * MIN and info.latest_fetch == PAST and info.data_horizon <= info.created_at
    assert info.raw_fetch_kinds == {"initial_load": 2}                                                     # the first-copy label is kept: confirmations do not rewrite it
    # a quiet sweep one hour later (same raw files, new confirmations) gives a LATER horizon from a NEW snapshot
    checks.write_text(checks.read_text() + "\n".join(json.dumps({"at": iso(pd.Timestamp.now(tz="UTC") - 5 * MIN + i * MIN), "key": k, "result": "unchanged",
                                                                    "method": "etag", "sha256": raw[k]}) for i, k in enumerate(KEYS)) + "\n")
    s2 = make(world, pd.Timestamp.now(tz="UTC"))
    info2 = snap.read_snapshot_info(store, s2.id, rd, tmp / "hz", now=PAST.to_pydatetime())
    assert s2.id != s.id and info2.data_horizon > info.data_horizon and info2.created_at >= info.created_at
    assert info.snapshot_id != info2.snapshot_id and info.data_horizon == PAST + 5 * MIN                  # the earlier snapshot's horizon did not move


def test_the_snapshot_is_refused_when_phase_1_state_is_not_fit(tmp_path):
    dcfg = dataclasses.replace(load_data_cfg(load_config()), root=tmp_path)
    with pytest.raises(W.WindowSnapshotError, match="no validation"):
        W.phase1_inputs(dcfg)
    dcfg.validation_status.parent.mkdir(parents=True)
    dcfg.validation_status.write_text(json.dumps({"table_sha256": {"x": "1"}, "ok": True, "report": "r", "validated_at": "t", "depth_charts_2025plus": True}))
    with pytest.raises(W.WindowSnapshotError, match="changed since"):
        W.phase1_inputs(dcfg)
    dcfg.build_state.write_text(json.dumps({"pbp_parts": {}, "tables": {"x": {"sha256": "1"}}}))
    dcfg.validation_status.write_text(json.dumps({"table_sha256": {"x": "1"}, "ok": False, "report": "r", "validated_at": "t", "depth_charts_2025plus": True}))
    with pytest.raises(W.WindowSnapshotError, match="ERROR"):
        W.phase1_inputs(dcfg)
