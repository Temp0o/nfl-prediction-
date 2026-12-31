"""The kickoff weather: what is asked, what is kept, and that a bad answer never replaces a good one. No test reaches the network."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from nflpred.config import load_config
from nflpred.data.pregame import PregameData
from nflpred.live import weather

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2027, 1, 1, 12, tzinfo=timezone.utc)
KICK = "2027-01-03T18:00:00Z"                              # 13:00 at UTC-5


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried to open a connection")
    monkeypatch.setattr("socket.socket.connect", refuse)
    monkeypatch.setattr(weather, "PAUSE", 0)


def games(*rows):
    base = {"game_id": "g1", "season": 2026, "stadium_id": "GNB00", "kickoff_utc": KICK, "neutral_site": False, "game_type": "REG"}
    return pd.DataFrame([{**base, **r} for r in rows or [{}]])


def period(hour, temp=20, wind="10 mph", rain=30, **extra):
    start = datetime(2027, 1, 3, 0, tzinfo=timezone(timedelta(hours=-5))) + timedelta(hours=hour)
    return {"startTime": start.isoformat(), "endTime": (start + timedelta(hours=1)).isoformat(), "temperature": temp, "temperatureUnit": "F", "windSpeed": wind,
            "windDirection": "NW", "shortForecast": "Light Snow", "probabilityOfPrecipitation": {"value": rain}, **extra}


class Fake:
    def __init__(self, periods=None, link="https://api.weather.gov/gridpoints/GRB/1,2/forecast/hourly", broken=()):
        self.periods = periods if periods is not None else [period(h) for h in range(10, 20)]
        self.link, self.broken, self.asked = link, broken, []

    def __call__(self, url):
        self.asked.append(url)
        if any(b in url for b in self.broken):
            raise OSError("timed out")
        if "/points/" in url:
            return {"properties": {"forecastHourly": self.link}}
        return {"properties": {"updateTime": "2027-01-01T09:30:00+00:00", "periods": self.periods}}


def one(fake, now=NOW, **game):
    return weather.forecast(games(game), None, now, fetch=fake)["g1"]


def test_normal_case():
    fake = Fake([period(12, 99, "90 mph", 99), period(13, 21, "8 mph", 10), period(14, 25, "17 mph", 60), period(15, 26, "12 mph", 40), period(16, wind="80 mph", rain=100)])
    e = one(fake)
    assert e == {"state": "forecast", "stadium_id": "GNB00", "roof": "open", "kickoff_utc": KICK, "fetched_at_utc": "2027-01-01T12:00:00Z", "temperature_f": 21, "wind_mph": 17,
                 "wind_direction": "NW", "rain_chance": 60, "text": "Light Snow", "issued_utc": "2027-01-01T09:30:00Z"}
    assert fake.asked[0] == "https://api.weather.gov/points/44.5013,-88.0622"


def test_trailing_zeros_are_not_sent():
    fake = Fake()
    one(fake, stadium_id="DAL00")
    one(fake, stadium_id="DET00")
    one(fake, stadium_id="BAL00")
    assert fake.asked[2] == "https://api.weather.gov/points/39.278,-76.6227"


def test_wind_range_null_rain_and_celsius():
    e = one(Fake([period(13, -5, "5 to 10 mph", None, temperatureUnit="C"), period(14, wind="10 to 20 mph", rain=None), period(15, rain=None)]))
    assert (e["temperature_f"], e["wind_mph"], e["rain_chance"]) == (23, 20, None)


def test_kickoff_between_two_period_starts():
    e = one(Fake([period(h, temp=h) for h in range(10, 20)]), kickoff_utc="2027-01-03T18:25:00Z")
    assert e["temperature_f"] == 13


@pytest.mark.parametrize("hours", [range(14, 20), range(8, 11), [13, 15, 16], []])
def test_kickoff_not_covered_by_a_near_forecast_fails(hours):
    assert one(Fake([period(h) for h in hours]))["state"] == "failed"


def test_far_kickoff_past_the_feed_is_too_early():
    e = one(Fake([period(h) for h in range(8, 11)]), now=NOW - timedelta(days=4))
    assert e["state"] == "too early" and e["beyond_feed"]


@pytest.mark.parametrize("change", [{"temp": 131}, {"temp": -41}, {"temp": None}, {"temp": float("nan")}, {"wind": "101 mph"}, {"wind": "calm"}, {"wind": "20 km/h"},
                                    {"wind": None}, {"rain": 101}, {"rain": -1}])
def test_values_outside_the_limits_fail_the_game(change):
    assert one(Fake([period(13, **change), period(14), period(15)]))["state"] == "failed"


@pytest.mark.parametrize("link", ["https://example.com/x", "http://api.weather.gov/x", "https://api.weather.gov.example.com/x", "https://api.weather.gov@example.com/x"])
def test_wrong_forecast_link_is_not_followed(link):
    fake = Fake(link=link)
    assert one(fake)["state"] == "failed"
    assert len(fake.asked) == 1


def test_redirect_to_another_host_is_refused():
    with pytest.raises(ValueError):
        weather._SameHost().redirect_request(None, None, 301, "", {}, "https://example.com/x")


def test_one_stadium_failing_does_not_stop_the_others():
    fake = Fake(broken=("44.5013",))
    found = weather.forecast(games({}, {"game_id": "g2", "stadium_id": "BUF00"}), None, NOW, fetch=fake)
    assert (found["g1"]["state"], found["g2"]["state"]) == ("failed", "forecast")
    assert sum("44.5013" in u for u in fake.asked) == 3


def test_an_outage_is_not_asked_again_for_every_stadium():
    fake = Fake(broken=["api.weather.gov"])
    found = weather.forecast(games(*({"game_id": s, "stadium_id": s} for s in ("GNB00", "CHI98", "CLE00", "DEN00", "PIT00"))), None, NOW, fetch=fake)
    assert len(fake.asked) == 2 * weather.TRIES and all(e["state"] == "failed" for e in found.values())


@pytest.mark.parametrize("game, state", [({"stadium_id": "MIN01"}, "indoors"), ({"stadium_id": "LAX01"}, "indoors"), ({"stadium_id": "LON00", "neutral_site": True}, "no forecast source"),
                                         ({"stadium_id": "JAX00", "neutral_site": True}, "no forecast source"),       # played at Tottenham, filed under Jacksonville
                                         ({"kickoff_utc": "2027-01-10T18:00:00Z"}, "too early"), ({"stadium_id": "ATL97", "kickoff_utc": "2027-01-10T18:00:00Z"}, "too early")])
def test_no_request_when_none_is_needed(game, state):
    fake = Fake()
    assert one(fake, **game)["state"] == state
    assert fake.asked == []


def test_retractable_roof_and_super_bowl_are_asked():
    e = one(Fake(), stadium_id="HOU00")
    assert (e["state"], e["roof"]) == ("forecast", "retractable")
    assert one(Fake(), neutral_site=True, game_type="SB")["state"] == "forecast"


def test_games_already_begun_are_left_out():
    assert weather.forecast(games({"kickoff_utc": "2027-01-01T12:00:00Z"}), None, NOW, fetch=Fake()) == {}


def cfg_at(tmp_path):
    return load_config(root=tmp_path)


def test_merge_keeps_failures_and_begun_games(tmp_path):
    cfg = cfg_at(tmp_path)
    first = weather.forecast(games({}, {"game_id": "g2", "stadium_id": "BUF00"}), None, NOW, fetch=Fake())
    path = weather.save(cfg, 2026, first, NOW)
    later = NOW + timedelta(hours=6)
    failed = weather.forecast(games({}, {"game_id": "g3", "stadium_id": "CHI98"}), None, later, fetch=Fake(broken=("points",)))
    body = json.loads(weather.save(cfg, 2026, failed, later).read_text())
    assert body["games"]["g1"] == first["g1"] and body["games"]["g2"] == first["g2"] and body["games"]["g3"]["state"] == "failed"
    assert (body["schema"], body["source"], body["fetched_at_utc"]) == (1, "US National Weather Service", "2027-01-01T18:00:00Z")
    after = datetime(2027, 1, 3, 19, tzinfo=timezone.utc)
    changed = {"g1": {**first["g1"], "temperature_f": 99}, "g4": first["g1"]}
    body = json.loads(weather.save(cfg, 2026, changed, after).read_text())
    assert body["games"]["g1"] == first["g1"] and "g4" not in body["games"]
    assert list(path.parent.iterdir()) == [path]


def test_a_shorter_feed_does_not_replace_a_forecast(tmp_path):
    cfg = cfg_at(tmp_path)
    early = NOW - timedelta(days=4)
    first = weather.forecast(games(), None, early, fetch=Fake())
    weather.save(cfg, 2026, first, early)
    short = weather.forecast(games(), None, early, fetch=Fake([period(h) for h in range(8, 11)]))
    assert json.loads(weather.save(cfg, 2026, short, early).read_text())["games"]["g1"] == first["g1"]


def test_a_write_that_fails_leaves_the_old_file(tmp_path, monkeypatch):
    cfg = cfg_at(tmp_path)
    found = weather.forecast(games(), None, NOW, fetch=Fake())
    path = weather.save(cfg, 2026, found, NOW)
    before = path.read_bytes()

    def broken(*a):
        raise OSError("disk full")
    monkeypatch.setattr(weather.os, "replace", broken)
    with pytest.raises(OSError):
        weather.save(cfg, 2026, found, NOW + timedelta(hours=1))
    assert path.read_bytes() == before and list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("broken, rows, code", [(("points",), [{}], 1), (("44.5013",), [{}, {"game_id": "g2", "stadium_id": "BUF00"}], 0), ((), [{"stadium_id": "MIN01"}], 0)])
def test_command_fails_only_when_every_request_failed(tmp_path, monkeypatch, capsys, broken, rows, code):
    soon = f"{datetime.now(timezone.utc) + timedelta(days=1):%Y-%m-%dT%H:00:00Z}"
    start = weather.when(soon)
    periods = [{**period(0), "startTime": (start + timedelta(hours=h)).isoformat(), "endTime": (start + timedelta(hours=h + 1)).isoformat()} for h in range(3)]
    monkeypatch.setattr(PregameData, "table", lambda self, name: games(*[{**r, "kickoff_utc": soon} for r in rows]))
    real = weather.forecast
    monkeypatch.setattr(weather, "forecast", lambda g, d, now: real(g, d, now, fetch=Fake(periods, broken=broken)))
    assert weather.main(2026, cfg_at(tmp_path)) == code
    assert len(capsys.readouterr().out.strip().splitlines()) == 1
    assert weather.path_of(cfg_at(tmp_path), 2026).exists()


def test_table_covers_every_home_stadium():
    assert all(25 <= lat <= 48.5 and -123 <= lon <= -70 and roof in ("open", "fixed", "retractable") for lat, lon, roof in weather.STADIUMS.values())
    d = PregameData(load_config(root=ROOT)).table("dim_game")
    d = d[d["season"].isin([2025, 2026])]
    home = d[~d["neutral_site"].astype(bool) | (d["game_type"] == "SB")]
    assert set(home["stadium_id"]) <= set(weather.STADIUMS)
    assert home["home_team"][home["game_type"] != "SB"].nunique() == 32
    assert {s for s, (_, _, roof) in weather.STADIUMS.items() if roof == "fixed"} == {"DET00", "MIN01", "NOR00", "VEG00", "LAX01"}
    assert {s for s, (_, _, roof) in weather.STADIUMS.items() if roof == "retractable"} == {"ATL97", "DAL00", "HOU00", "IND00", "PHO00"}
