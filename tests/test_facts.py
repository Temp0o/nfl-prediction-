"""The facts beside a game: right sums and ranks, only games played before this one, and no betting line."""
import pandas as pd

from nflpred.ui import facts

COLUMNS = ["penalty_yards", "off_pass_yards", "off_sack_yards_lost", "off_rush_yards", "def_pass_yards", "def_sack_yards_lost", "def_rush_yards", "off_dropback_epa_sum", "off_dropback_n", "off_rush_epa_sum", "off_rush_n",
           "def_dropback_epa_sum", "def_dropback_n", "def_rush_epa_sum", "def_rush_n", "def_interceptions", "def_fumbles_lost", "off_interceptions", "off_fumbles_lost", "def_sacks", "off_sacks"]


def team_games():
    rows = [("g1", "A", True, 30, 10), ("g1", "B", False, 10, 30), ("g2", "A", False, 20, 24), ("g2", "C", True, 24, 20)]
    return pd.DataFrame([{"game_id": g, "team": t, "is_home": h, "neutral_site": False, "points_for": f, "points_against": a, **{c: 10.0 for c in COLUMNS}, "off_pass_yards": 200.0 + f} for g, t, h, f, a in rows])


def test_season_figures_are_per_game_and_rank_the_better_side_first():
    f = facts.season_figures(team_games())
    assert f.loc["A", "points"] == 25 and f.loc["A", "allowed"] == 17 and f.loc["C", "points"] == 24 and f.loc["A", "games"] == 2
    assert f.loc["A", "points_rank"] == 1 and f.loc["B", "points_rank"] == 3                                  # more points is better
    assert f.loc["A", "allowed_rank"] == 1 and f.loc["B", "allowed_rank"] == 3                                # fewer allowed is better
    assert f.loc["A", "pass_yards"] == 200 + 25 - 10 and f.loc["A", "turnovers"] == 0
    assert facts.split(team_games(), "A", True) == {"won": 1, "lost": 0, "tied": 0} and facts.split(team_games(), "A", False) == {"won": 0, "lost": 1, "tied": 0}


def test_every_score_is_written_once_and_an_unplayed_game_has_none():
    g = pd.DataFrame({"game_id": ["a", "b", "c"], "season": [2026] * 3, "week": [1, 1, 22], "gameday": ["2026-09-10", "2026-09-13", "2027-02-14"], "home_team": ["H", "X", "H"], "away_team": ["A", "Y", "X"],
                      "home_score": [20.0, 7.0, None], "away_score": [17.0, 7.0, None], "overtime": [1.0, 0.0, None], "neutral_site": [False, True, True], "game_type": ["REG", "REG", "SB"], "is_played": [True, True, False]})
    s = facts.scores(g)["2026"]
    assert s["start"] == "2026-09-10" and s["games"].split(";") == ["1,A,H,17,20,0,o", "1,Y,X,7,7,3,n", "22,X,H,,,157,nS"]


def test_a_quarterback_is_found_by_name_and_two_of_one_name_are_told_apart_by_team():
    names = pd.DataFrame({"display_name": ["Q One", "Same Name", "Same Name"]}, index=["1", "2", "3"])
    base = {"started": True, "attempts": 30, "completions": 20, "pass_yards": 250.0, "pass_td": 2, "interceptions": 1, "sacks": 2, "epa_sum": 6.0, "epa_n": 32}
    q = pd.DataFrame([{"qb_id": "1", "team": "A", **base}, {"qb_id": "1", "team": "B", **base}, {"qb_id": "2", "team": "A", **base}, {"qb_id": "3", "team": "B", **base}])
    x = facts.quarterback(q, names, "Q One", "B")
    assert (x["games"], x["yards"], x["td"], x["teams"]) == (2, 500, 4, 2)
    assert facts.quarterback(q, names, "Same Name", "B")["yards"] == 250 and facts.quarterback(q, names, "Same Name", "C") is None
    assert facts.quarterback(q, names, "Nobody", "A") is None and facts.quarterback(q, names, None, "A") is None


def test_leaders_are_one_runner_and_two_receivers():
    pl = pd.DataFrame([{"game_id": g, "team": "A", "id": i, "name": i, "kind": k, "n": n, "yards": y, "td": 0} for g, i, k, n, y in
                       (("g1", "r1", "run", 10, 50.0), ("g2", "r1", "run", 10, 60.0), ("g1", "r2", "run", 20, 100.0), ("g1", "c1", "catch", 5, 90.0), ("g1", "c2", "catch", 9, 80.0), ("g1", "c3", "catch", 9, 10.0))])
    assert [(x["kind"], x["name"], x["yards"]) for x in facts.leaders(pl, "A")] == [("run", "r1", 110), ("catch", "c1", 90), ("catch", "c2", 80)] and facts.leaders(pl, "B") == []


def test_only_earlier_games_count(monkeypatch):
    """The figures beside a finished game must not contain that game or a later one."""
    t = team_games()
    for c in ("off_completions",):
        t[c] = 1
    games = pd.DataFrame({"game_id": ["g1", "g2"], "season": 2026, "week": [1, 2], "gameday": ["2026-09-13", "2026-09-20"], "kickoff_utc": ["2026-09-13T17:00:00Z", "2026-09-20T17:00:00Z"], "home_team": ["A", "C"], "away_team": ["B", "A"],
                          "home_score": [30, 24], "away_score": [10, 20], "overtime": 0, "neutral_site": False, "game_type": "REG", "is_played": True, "stadium_id": "X", "roof": "outdoors", "surface": "grass", "referee": None, "temp": 60.0,
                          "wind": 5.0, "home_coach": "h", "away_coach": "a", "home_rest": 7, "away_rest": 7, "pbp_n_plays": 150})
    q = pd.DataFrame({"season": 2026, "game_id": ["g1", "g2"], "qb_id": "1", "team": "A", "started": True, "attempts": 30, "completions": 20, "pass_yards": [100.0, 999.0], "pass_td": 1, "interceptions": 0, "sacks": 0, "epa_sum": 1.0, "epa_n": 30})
    tables = {"dim_game": games, "team_game": t.assign(season=2026), "qb_game": q, "dim_player": pd.DataFrame({"gsis_id": ["1"], "display_name": ["Q One"]}), "player_game_snaps": q, "injury_report": q}

    class Fake:
        def __init__(self, *a):
            pass

        def table(self, name):
            return tables[name]
        research_table = table
    monkeypatch.setattr(facts, "PregameData", Fake)
    monkeypatch.setattr(facts, "load_data_cfg", lambda c: None)
    monkeypatch.setattr(facts, "player_games", lambda c, s, n: pd.DataFrame(columns=["game_id", "team", "id", "name", "kind", "n", "yards", "td"]))
    w = [{"game_id": "g2", "kickoff_utc": "2026-09-20T17:00:00Z", "home": "C", "away": "A", "teams": {"away": {"quarterback": {"name": "Q One"}}}}]
    x = facts.gather(None, w, 2026)["games"]["g2"]
    assert x["away"]["figures"]["games"] == 1 and x["away"]["figures"]["points"][0] == 30 and x["away"]["qb"]["yards"] == 100 and x["home"]["figures"] is None
