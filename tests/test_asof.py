import pandas as pd
import pytest

from nflpred.data.asof import LeakageError, asof_join, assert_known_by, kickoff_utc, snapshot_cutoff


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_kickoff_handles_dst_and_flags_missing_time(cfg):
    k = kickoff_utc(["2023-09-10", "2023-11-12", "2023-09-10"], ["13:00", "13:00", None], cfg.asof)
    assert k.kickoff_utc[0] == ts("2023-09-10 17:00")      # EDT = UTC-4
    assert k.kickoff_utc[1] == ts("2023-11-12 18:00")      # EST = UTC-5
    assert list(k.kickoff_estimated) == [False, False, True]
    assert k.kickoff_utc[2] == k.kickoff_utc[0]            # fell back to the 13:00 ET default


@pytest.mark.parametrize("kick_local, early_local", [
    ("2023-10-08 13:00", "2023-10-03 09:00"),   # Sunday -> Tuesday of that week
    ("2023-10-05 20:15", "2023-10-03 09:00"),   # Thursday night
    ("2023-10-09 20:15", "2023-10-03 09:00"),   # Monday night: Tuesday a full 6 days earlier
    ("2023-11-12 13:00", "2023-11-07 09:00"),   # after the November clock change
])
def test_early_cutoff_is_tuesday_morning_eastern(cfg, kick_local, early_local):
    kick = pd.Series([pd.Timestamp(kick_local, tz="America/New_York").tz_convert("UTC")])
    want = pd.Timestamp(early_local, tz="America/New_York").tz_convert("UTC")
    assert snapshot_cutoff(kick, "early", cfg.asof)[0] == want


def test_final_cutoff_and_unknown_name(cfg):
    kick = pd.Series([ts("2023-10-08 17:00")])
    assert snapshot_cutoff(kick, "final", cfg.asof)[0] == ts("2023-10-08 15:30")
    with pytest.raises(ValueError):
        snapshot_cutoff(kick, "whenever", cfg.asof)


def test_cutoff_is_always_before_kickoff(cfg):
    days = pd.date_range("2022-09-08", "2023-02-12", freq="D")
    k = kickoff_utc(days, ["13:00"] * len(days), cfg.asof)["kickoff_utc"]
    for name in ("early", "final"):
        assert (snapshot_cutoff(k, name, cfg.asof) < k).all()


@pytest.fixture
def events():
    return pd.DataFrame({"team": ["A", "A", "A", "B"],
                         "known_at": [ts("2023-10-01 12:00"), ts("2023-10-05 12:00"), ts("2023-10-09 12:00"),
                                      ts("2023-10-02 12:00")],
                         "value": [1, 2, 3, 10]})


def test_asof_join_picks_latest_strictly_before_and_never_the_future(events):
    games = pd.DataFrame({"team": ["A", "A", "B", "A", "C"],
                          "cutoff": [ts("2023-10-06 00:00"), ts("2023-10-05 12:00"), ts("2023-10-01 00:00"),
                                     ts("2023-09-30 00:00"), ts("2023-10-06 00:00")]})
    out = asof_join(games, events, by="team", left_time="cutoff", right_time="known_at")
    assert out["value"].tolist()[0] == 2                 # latest known before Oct 6
    assert out["value"].tolist()[1] == 1                 # event exactly AT the cutoff is excluded (strict)
    assert pd.isna(out["value"][2]) and pd.isna(out["value"][3]) and pd.isna(out["value"][4])
    assert_known_by(out.dropna(subset=["asof_known_at"]), "asof_known_at", "cutoff")   # audit passes


def test_asof_join_preserves_left_order_and_index(events):
    games = pd.DataFrame({"team": ["B", "A"], "cutoff": [ts("2023-12-01"), ts("2023-10-02")]}, index=[7, 3])
    out = asof_join(games, events, by="team", left_time="cutoff", right_time="known_at")
    assert list(out.index) == [7, 3] and out["value"].tolist() == [10, 1]


def test_naive_timestamps_are_rejected(events):
    games = pd.DataFrame({"team": ["A"], "cutoff": [pd.Timestamp("2023-10-06")]})
    with pytest.raises(ValueError, match="timezone-aware"):
        asof_join(games, events, by="team", left_time="cutoff", right_time="known_at")


def test_assert_known_by_catches_future_information():
    df = pd.DataFrame({"known": [ts("2023-10-01"), ts("2023-10-07")], "cutoff": [ts("2023-10-05")] * 2})
    with pytest.raises(LeakageError, match="1 rows"):
        assert_known_by(df, "known", "cutoff")
