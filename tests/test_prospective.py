import numpy as np
import pandas as pd
import pytest

from nflpred.evaluation import prospective as PR


def _pred(game, status, issued, kickoff, p, gah=0, gaa=0, pid=None):
    return {"kind": "prediction", "game_id": game, "prediction": {"status": status, "issued_at": issued, "kickoff_utc": kickoff, "p_home_win": p,
                                                                  "games_ahead_home": gah, "games_ahead_away": gaa, "prediction_id": pid or f"{game}-{status}-{issued}"}}


KO = "2027-09-12T17:00:00Z"


def test_selection_prefers_official_then_the_last_eligible_provisional_then_missing():
    games = pd.DataFrame({"game_id": ["a", "b", "c", "d", "e"], "kickoff_utc": [KO] * 5})
    entries = [
        _pred("a", "provisional", "2027-09-11T10:00:00Z", KO, 0.40), _pred("a", "official", "2027-09-12T15:00:00Z", KO, 0.70),
        _pred("b", "provisional", "2027-09-10T10:00:00Z", KO, 0.30), _pred("b", "provisional", "2027-09-12T15:30:00Z", KO, 0.60),
        _pred("b", "provisional", "2027-09-12T16:00:00Z", KO, 0.90, gah=1),                     # not eligible: a game ahead
        _pred("c", "provisional", "2027-09-12T17:00:00Z", KO, 0.80),                            # written at kickoff: never eligible
        {"kind": "window_closed", "game_id": "d"},
    ]
    sel = PR.select_entries(entries, games, allow_provisional_fallback=True).set_index("game_id")
    assert sel.loc["a", "source"] == PR.OFFICIAL and sel.loc["a", "p_home_win"] == 0.70
    assert sel.loc["b", "source"] == PR.FALLBACK and sel.loc["b", "p_home_win"] == 0.60
    assert sel.loc[["c", "d", "e"], "source"].eq(PR.MISSING).all() and sel.loc[["c", "d", "e"], "p_home_win"].isna().all()
    strict = PR.select_entries(entries, games, allow_provisional_fallback=False).set_index("game_id")
    assert strict.loc["a", "source"] == PR.OFFICIAL and strict.loc["b", "source"] == PR.MISSING


def test_a_rescheduled_game_keeps_its_entry_and_is_flagged():
    games = pd.DataFrame({"game_id": ["a"], "kickoff_utc": ["2027-09-13T00:15:00Z"]})              # moved after the entry was written
    sel = PR.select_entries([_pred("a", "official", "2027-09-12T15:00:00Z", KO, 0.7)], games, allow_provisional_fallback=False)
    assert sel.loc[0, "source"] == PR.OFFICIAL and bool(sel.loc[0, "kickoff_changed"])


def _season(n=300, seed=2, cover=0.95):
    rng = np.random.default_rng(seed)
    gid = [f"g{i}" for i in range(n)]
    margin = np.where(rng.random(n) < 0.56, rng.integers(1, 20, n), -rng.integers(1, 20, n)).astype(float)
    margin[:2] = 0.0
    games = pd.DataFrame({"game_id": gid, "kickoff_utc": [KO] * n, "season": 2027, "week": np.arange(n) // 16 + 1, "margin": margin, "is_playoff": np.arange(n) >= 287})
    right = rng.random(n) < 0.66
    p = np.where(right == (margin > 0), 0.68, 0.32)
    covered = rng.random(n) < cover
    entries = [_pred(g, "official", "2027-09-12T15:00:00Z", KO, float(pp)) for g, pp, c in zip(gid, p, covered) if c]
    return games, entries, p, covered


def test_missing_entries_count_as_wrong_in_the_primary_figure_but_never_enter_log_loss():
    games, entries, p, covered = _season()
    r = PR.prospective_report(entries, games, allow_provisional_fallback=False, primary_tier=True, n_boot=200)
    nt = games["margin"].to_numpy() != 0
    right = ((p >= 0.5) == (games["margin"].to_numpy() > 0)) & covered
    assert r["n_non_tie"] == nt.sum() and r["coverage"]["missing"] == int((~covered & nt).sum())
    assert r["primary_all_games"]["n"] == nt.sum() and r["primary_all_games"]["correct"] == int((right & nt).sum())
    assert r["primary_all_games"]["label"].startswith("prospective: ")
    cg = r["covered_games"]
    assert cg["n"] == int((covered & nt).sum()) and cg["label"] is None
    assert cg["accuracy"] > r["primary_all_games"]["accuracy"]                                   # the covered-only figure flatters; the primary does not
    prob_metrics = {"logloss", "brier", "calibration", "ece", "reliability", "by_confidence_band", "market", "comparisons"}
    assert not prob_metrics & set(r["primary_all_games"])                                       # nothing computed from the invented 0/1 probabilities
    assert all(not prob_metrics & set(v) for v in r["primary_all_games"]["by_season"].values())
    assert r["operationally_incomplete"] == (r["official_share"] < 0.9)


def test_low_official_coverage_is_flagged_and_with_no_entries_everything_is_wrong():
    games, entries, p, covered = _season(cover=0.5, seed=4)
    r = PR.prospective_report(entries, games, allow_provisional_fallback=True, primary_tier=True, n_boot=100)
    assert r["operationally_incomplete"]
    r0 = PR.prospective_report([], games, allow_provisional_fallback=True, primary_tier=True, n_boot=100)
    assert r0["primary_all_games"]["correct"] == 0 and r0["covered_games"] is None and r0["primary_all_games"]["label"] == "prospective: REFUTED"


def test_official_entries_at_or_after_kickoff_and_entries_with_a_game_ahead_on_either_side_are_not_eligible():
    games = pd.DataFrame({"game_id": ["a", "b", "c", "d"], "kickoff_utc": [KO] * 4})
    entries = [
        _pred("a", "official", "2027-09-12T17:00:00Z", KO, 0.7),                                # official, written at kickoff
        _pred("b", "official", "2027-09-12T18:00:00Z", KO, 0.7),                                # official, written after kickoff
        _pred("c", "provisional", "2027-09-12T16:00:00Z", KO, 0.7, gah=0, gaa=1),               # away team a game ahead
        _pred("d", "provisional", "2027-09-12T16:00:00Z", KO, 0.7, gah=1, gaa=0),               # home team a game ahead
    ]
    sel = PR.select_entries(entries, games, allow_provisional_fallback=True).set_index("game_id")
    assert sel["source"].eq(PR.MISSING).all()


def test_timestamps_with_offsets_and_naive_timestamps_are_compared_in_utc():
    games = pd.DataFrame({"game_id": ["a", "b", "c"], "kickoff_utc": [KO, KO, "2027-09-12 17:00:00"]})       # naive kickoff = UTC
    entries = [
        _pred("a", "official", "2027-09-12T12:30:00-04:00", KO, 0.7),                          # 16:30 UTC: before kickoff
        _pred("b", "official", "2027-09-12T13:30:00-04:00", KO, 0.7),                          # 17:30 UTC: after kickoff
        _pred("c", "official", "2027-09-12 16:59:00", "2027-09-12 17:00:00", 0.7),             # naive issued time = UTC: before
    ]
    sel = PR.select_entries(entries, games, allow_provisional_fallback=False).set_index("game_id")
    assert sel.loc["a", "source"] == PR.OFFICIAL and sel.loc["b", "source"] == PR.MISSING and sel.loc["c", "source"] == PR.OFFICIAL
    assert not sel["kickoff_changed"].any()


def test_entries_of_another_role_are_refused_not_mixed_in():
    games = pd.DataFrame({"game_id": ["a"], "kickoff_utc": [KO]})
    e = {**_pred("a", "official", "2027-09-12T15:00:00Z", KO, 0.7), "role": "shadow"}
    with pytest.raises(ValueError, match="role"):
        PR.select_entries([e], games, allow_provisional_fallback=False)
    ok = {**e, "role": "primary"}
    assert PR.select_entries([ok], games, allow_provisional_fallback=False).loc[0, "source"] == PR.OFFICIAL


def test_the_one_sided_level_reaches_the_primary_figure():
    games, entries, p, covered = _season()
    r = PR.prospective_report(entries, games, allow_provisional_fallback=False, primary_tier=True, n_boot=200, alpha_one_sided=0.02)
    prim = r["primary_all_games"]
    assert prim["alpha_one_sided"] == 0.02
    from nflpred.evaluation import straight_up as SU
    assert prim["exact_one_sided_95_lower"] == pytest.approx(SU.clopper_pearson(prim["correct"], prim["n"], 0.02, 0.02)[0])
