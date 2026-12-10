"""Downloader behaviour against a local HTTP server: conditional refresh, redirects, corruption, supersede/prune."""
import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from nflpred.data import download as dl
from nflpred.data import ledger
from nflpred.data.settings import load_data_cfg
from nflpred.data.sources import Item, Source


class _Site:
    def __init__(self):
        self.files = {}      # path -> dict(body, etag)
        self.redirects = {}  # path -> path
        self.truncate = set()
        self.hits = []

    def put(self, path, body, etag):
        self.files[path] = {"body": body, "etag": etag}


@pytest.fixture
def site():
    s = _Site()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def _serve(self, head):
            s.hits.append((self.command, self.path))
            if self.path in s.redirects:
                self.send_response(302); self.send_header("Location", s.redirects[self.path]); self.end_headers(); return
            f = s.files.get(self.path)
            if f is None:
                self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
            self.send_response(200)
            self.send_header("Content-Length", str(len(f["body"])))
            self.send_header("ETag", f["etag"])
            self.send_header("Last-Modified", "Sat, 28 Nov 2026 19:06:56 GMT")
            self.end_headers()
            if not head:
                body = f["body"][: len(f["body"]) // 2] if self.path in s.truncate else f["body"]
                self.wfile.write(body)

        def do_HEAD(self): self._serve(True)
        def do_GET(self): self._serve(False)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    s.base = f"http://127.0.0.1:{srv.server_address[1]}"
    yield s
    srv.shutdown()


@pytest.fixture
def dcfg(tmp_cfg):
    return load_data_cfg(tmp_cfg)


def item(site, path="/pbp/p_{season}.csv.gz", name="pbp", season=2026, ledger_kind=None):
    src = Source(name, site.base + path, path.rsplit("/", 1)[1], 1999, True, ledger=ledger_kind)
    return Item(src, season)


def gz(text: str) -> bytes:
    return gzip.compress(text.encode(), mtime=0)


def test_initial_download_writes_file_sidecar_and_log(site, dcfg):
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id\ng1,1\n"), '"a"')
    it = item(site)
    out = dl.update_item(dcfg, it)
    assert out.action == "downloaded" and out.fetch_kind == "initial_load"
    p = dl.raw_path(dcfg, it)
    meta = dl.read_sidecar(p)
    assert meta["sha256"] == out.sha256 and meta["etag"] == '"a"' and meta["previous_sha256"] is None
    log = [json.loads(l) for l in dcfg.ingest_log.read_text().splitlines()]
    assert log[-1]["action"] == "downloaded" and log[-1]["fetch_kind"] == "initial_load"


def test_unchanged_etag_skips_download(site, dcfg):
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id\ng1,1\n"), '"a"')
    it = item(site)
    dl.update_item(dcfg, it)
    site.hits.clear()
    out = dl.update_item(dcfg, it)
    assert out.action == "unchanged"
    assert all(m == "HEAD" for m, _ in site.hits)  # no GET


def test_changed_etag_supersedes_old_version_and_marks_refresh(site, dcfg):
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id\ng1,1\n"), '"a"')
    it = item(site)
    first = dl.update_item(dcfg, it)
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id\ng1,1\ng2,1\n"), '"b"')
    out = dl.update_item(dcfg, it)
    assert out.action == "downloaded" and out.fetch_kind == "refresh" and out.replaced
    meta = dl.read_sidecar(dl.raw_path(dcfg, it))
    assert meta["previous_sha256"] == first.sha256
    kept = [p for ps in dl.list_superseded(dcfg).values() for p in ps]
    assert len(kept) == 1 and kept[0].exists()  # the old version is retained


def test_identical_bytes_with_new_etag_is_recorded_not_superseded(site, dcfg):
    body = gz("game_id,play_id\ng1,1\n")
    site.put("/pbp/p_2026.csv.gz", body, '"a"')
    it = item(site)
    dl.update_item(dcfg, it)
    site.put("/pbp/p_2026.csv.gz", body, '"b"')
    out = dl.update_item(dcfg, it)
    assert out.action == "same_content" and not dl.list_superseded(dcfg)


def test_absent_file_is_logged_not_an_error(site, dcfg):
    out = dl.update_item(dcfg, item(site, season=2027))
    assert out.action == "absent"
    assert json.loads(dcfg.ingest_log.read_text().splitlines()[-1])["action"] == "absent"


def test_truncated_download_is_rejected_and_leaves_no_file(site, dcfg):
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id\n" + "g1,1\n" * 500), '"a"')
    site.truncate.add("/pbp/p_2026.csv.gz")
    it = item(site)
    out = dl.update_item(dcfg, it)
    assert out.action == "error"
    assert not dl.raw_path(dcfg, it).exists() and not dl.raw_path(dcfg, it).with_name("p_2026.csv.gz.part").exists()


def test_truncated_refresh_keeps_previous_good_version(site, dcfg):
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id\ng1,1\n"), '"a"')
    it = item(site)
    good = dl.update_item(dcfg, it)
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id\n" + "g1,1\n" * 500), '"b"')
    site.truncate.add("/pbp/p_2026.csv.gz")
    out = dl.update_item(dcfg, it)
    assert out.action == "error"
    assert dl.read_sidecar(dl.raw_path(dcfg, it))["sha256"] == good.sha256 and not dl.list_superseded(dcfg)


def test_html_error_page_is_rejected(site, dcfg):
    site.put("/pbp/p_2026.csv", b"<html>rate limited</html>", '"a"')
    src = Source("inj", site.base + "/pbp/p_{season}.csv", "p_{season}.csv", 1999, True)
    out = dl.update_item(dcfg, Item(src, 2026))
    assert out.action == "error" and "CSV" in out.detail


def test_redirects_are_followed(site, dcfg):
    site.put("/real/p_2026.csv.gz", gz("game_id,play_id\ng1,1\n"), '"a"')
    site.redirects["/pbp/p_2026.csv.gz"] = "/real/p_2026.csv.gz"
    out = dl.update_item(dcfg, item(site))
    assert out.action == "downloaded"


def test_prune_is_dry_run_by_default_and_keeps_newest(site, dcfg):
    it = item(site)
    for i, tag in enumerate(["a", "b", "c", "d"]):
        site.put("/pbp/p_2026.csv.gz", gz(f"game_id,play_id\ng{i},1\n"), f'"{tag}"')
        dl.update_item(dcfg, it, now=f"2026-12-0{i + 1}T10:00:00Z")
    assert sum(len(v) for v in dl.list_superseded(dcfg).values()) == 3
    doomed = dl.prune_superseded(dcfg, keep=1)  # dry run
    assert len(doomed) == 2 and sum(len(v) for v in dl.list_superseded(dcfg).values()) == 3
    dl.prune_superseded(dcfg, keep=1, yes=True)
    left = [p for ps in dl.list_superseded(dcfg).values() for p in ps]
    assert len(left) == 1 and "20261203" in left[0].name  # newest superseded version survives
    assert dl.raw_path(dcfg, it).exists()  # the live file is never pruned


def test_refresh_ledger_records_only_new_games(site, dcfg):
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id,time_of_day\ng1,1,2026-09-10T20:00:00Z\n"), '"a"')
    it = item(site, ledger_kind="pbp_games")
    hook = ledger.record_refresh(dcfg)
    dl.update_all(dcfg, [it], on_refresh=hook)
    assert ledger.read(dcfg, "pbp_games").empty  # an initial load is never ledgered: its first-seen time is unknowable
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id,time_of_day\ng1,1,2026-09-10T20:00:00Z\n"
                                      "g2,1,2026-09-17T20:00:00Z\ng2,2,2026-09-17T23:30:00Z\n"), '"b"')
    dl.update_all(dcfg, [it], on_refresh=hook)
    led = ledger.read(dcfg, "pbp_games")
    assert list(led.game_id) == ["g2"] and led.fetch_kind.iloc[0] == "refresh" and led.n_plays_at_first_seen.iloc[0] == 2


def test_injury_ledger_records_new_and_changed_row_versions(site, dcfg):
    head = "season,week,team,gsis_id,report_status,date_modified\n"
    site.put("/inj/i_2026.csv", (head + "2026,1,KC,00-1,Out,\n").encode(), '"a"')
    src = Source("injuries", site.base + "/inj/i_{season}.csv", "i_{season}.csv", 2009, True, ledger="injury_rows")
    it = Item(src, 2026)
    hook = ledger.record_refresh(dcfg)
    dl.update_all(dcfg, [it], on_refresh=hook)
    assert ledger.read(dcfg, "injury_rows").empty
    site.put("/inj/i_2026.csv", (head + "2026,1,KC,00-1,Questionable,\n2026,1,KC,00-2,Out,\n").encode(), '"b"')
    dl.update_all(dcfg, [it], on_refresh=hook)
    led = ledger.read(dcfg, "injury_rows")
    statuses = sorted(r["report_status"] for r in led["row"])
    assert statuses == ["Out", "Questionable"]  # the changed row is a new version; the old one stays in the raw archive
    assert set(led.fetch_kind) == {"refresh"}


# ---------------------------------------------------------------- source checks (Phase 3 D9-B, additive)
def _checks(dcfg):
    return [json.loads(l) for l in dcfg.source_checks.read_text().splitlines()] if dcfg.source_checks.exists() else []


def test_an_unchanged_confirmation_is_logged_with_the_confirmed_copys_hash_and_changes_nothing_else(site, dcfg):
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id\ng1,1\n"), '"a"')
    it = item(site)
    first = dl.update_item(dcfg, it, now="2026-12-10T10:00:00Z")
    side, ingest, raw = dl.sidecar_path(dl.raw_path(dcfg, it)), dcfg.ingest_log, dl.raw_path(dcfg, it)
    before = (side.read_bytes(), ingest.read_bytes(), raw.read_bytes())
    out = dl.update_item(dcfg, it, now="2026-12-10T12:00:00Z")
    assert out.action == "unchanged"
    assert (side.read_bytes(), ingest.read_bytes(), raw.read_bytes()) == before        # sidecar, ingest log and the file itself are untouched
    last = _checks(dcfg)[-1]
    assert last == {"at": "2026-12-10T12:00:00Z", "key": it.key, "result": "unchanged", "method": "etag", "sha256": first.sha256, "etag": '"a"'}
    assert dl.read_sidecar(raw)["fetch_kind"] == "initial_load"                        # a confirmation never turns a first copy into a refresh


def test_every_successful_outcome_leaves_one_check_line_and_failures_leave_none(site, dcfg):
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id\ng1,1\n"), '"a"')
    it = item(site)
    dl.update_item(dcfg, it, now="2026-12-10T10:00:00Z")                                # downloaded
    dl.update_item(dcfg, it, now="2026-12-10T11:00:00Z")                                # unchanged
    body2 = gz("game_id,play_id\ng1,1\ng2,1\n")
    site.put("/pbp/p_2026.csv.gz", body2, '"b"')
    refreshed = dl.update_item(dcfg, it, now="2026-12-10T12:00:00Z")                    # downloaded (refresh)
    site.put("/pbp/p_2026.csv.gz", body2, '"c"')
    dl.update_item(dcfg, it, now="2026-12-10T13:00:00Z")                                # same_content
    dl.update_item(dcfg, item(site, season=2027), now="2026-12-10T14:00:00Z")           # absent: not a confirmation of anything
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id\n" + "g1,1\n" * 500), '"d"')
    site.truncate.add("/pbp/p_2026.csv.gz")
    assert dl.update_item(dcfg, it, now="2026-12-10T15:00:00Z").action == "error"      # failed download: nothing confirmed
    got = [(c["at"], c["result"], c["method"]) for c in _checks(dcfg)]
    assert got == [("2026-12-10T10:00:00Z", "downloaded", "download"), ("2026-12-10T11:00:00Z", "unchanged", "etag"),
                   ("2026-12-10T12:00:00Z", "downloaded", "download"), ("2026-12-10T13:00:00Z", "same_content", "content_hash")]
    assert _checks(dcfg)[2]["sha256"] == refreshed.sha256


def test_a_confirmation_names_the_copy_it_confirmed_so_it_cannot_vouch_for_a_later_version(site, dcfg):
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id\ng1,1\n"), '"a"')
    it = item(site)
    a = dl.update_item(dcfg, it, now="2026-12-10T10:00:00Z")
    dl.update_item(dcfg, it, now="2026-12-10T11:00:00Z")
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id\ng1,1\ng2,1\n"), '"b"')
    b = dl.update_item(dcfg, it, now="2026-12-10T12:00:00Z")
    by_sha = {}
    for c in _checks(dcfg):
        by_sha.setdefault(c["sha256"], []).append(c["at"])
    assert by_sha[a.sha256] == ["2026-12-10T10:00:00Z", "2026-12-10T11:00:00Z"] and by_sha[b.sha256] == ["2026-12-10T12:00:00Z"]


def test_the_weaker_last_modified_method_is_recorded_as_such(site, dcfg):
    site.put("/pbp/p_2026.csv.gz", gz("game_id,play_id\ng1,1\n"), '"a"')
    it = item(site)
    dl.update_item(dcfg, it, now="2026-12-10T10:00:00Z")
    p = dl.raw_path(dcfg, it)
    meta = dl.read_sidecar(p)
    meta["etag"] = None                                                                 # a source that sends no ETag
    dl.sidecar_path(p).write_text(json.dumps(meta))
    site.files["/pbp/p_2026.csv.gz"]["etag"] = '"zzz"'
    out = dl.update_item(dcfg, it, now="2026-12-10T11:00:00Z")
    assert out.action == "unchanged" and _checks(dcfg)[-1]["method"] == "last_modified+length"
