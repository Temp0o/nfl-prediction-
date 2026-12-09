import pytest

from nflpred.data.snapshot import SnapshotError, SnapshotStore


@pytest.fixture
def store(tmp_path):
    return SnapshotStore(tmp_path / "store", tmp_path / "manifests")


@pytest.fixture
def files(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("x,y\n1,2\n")
    b.write_text("p\n9\n")
    return {"a.csv": a, "b.csv": b}


def test_id_depends_only_on_content(store, files, tmp_path):
    s1 = store.create(files, note="first")
    s2 = store.create(files, note="second note, same bytes")
    assert s1.id == s2.id and s2.note == "first", "re-snapshotting identical data is a no-op"
    (tmp_path / "a.csv").write_text("x,y\n1,3\n")
    assert store.create(files).id != s1.id


def test_read_is_verified_and_survives_source_changes(store, files, tmp_path):
    snap = store.create(files)
    files["a.csv"].write_text("CHANGED")              # the original file drifts...
    assert store.read_csv(snap.id, "a.csv").iloc[0, 0] == 1   # ...the snapshot does not


def test_corruption_is_detected(store, files):
    snap = store.create(files)
    blob = store.path(snap.id, "a.csv")
    blob.write_text("tampered")
    assert any("mismatch" in p for p in store.verify(snap.id))
    with pytest.raises(SnapshotError, match="CORRUPT"):
        store.path(snap.id, "a.csv")


def test_missing_blob_and_unknown_ids(store, files):
    snap = store.create(files)
    assert store.exists(snap.id)
    store.path(snap.id, "b.csv").unlink()
    assert not store.exists(snap.id)
    with pytest.raises(SnapshotError):
        store.path(snap.id, "b.csv")
    with pytest.raises(SnapshotError):
        store.load("snap-nope")
    with pytest.raises(SnapshotError):
        store.path(snap.id, "not-in-snapshot.csv")


def test_cannot_snapshot_missing_file(store, tmp_path):
    with pytest.raises(SnapshotError):
        store.create({"x": tmp_path / "nope.csv"})


def test_materialize_restores_original_names(store, files, tmp_path):
    snap = store.create(files)
    out = store.materialize(snap.id, tmp_path / "out")
    assert (out / "a.csv").read_text() == "x,y\n1,2\n" and (out / "b.csv").read_text() == "p\n9\n"
