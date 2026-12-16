import numpy as np
import pandas as pd
import pytest

from nflpred.evaluation import prospective as PR


def _pred(game, status, issued, kickoff, p, gah=0, gaa=0, pid=None):
    return {"kind": "prediction", "role": "primary", "game_id": game, "prediction": {"status": status, "issued_at": issued, "kickoff_utc": kickoff, "p_home_win": p,
                                                                  "games_ahead_home": gah, "games_ahead_away": gaa, "prediction_id": pid or f"{game}-{status}-{issued}"}}


KO = "2027-09-12T17:00:00Z"


def test_selection_prefers_official_then_the_last_eligible_provisional_then_missing():
    games = pd.DataFrame({"game_id": ["a", "b", "c", "d", "e"], "kickoff_utc": [KO] * 5})
    entries = [
        _pred("a", "provisional", "2027-09-11T10:00:00Z", KO, 0.40), _pred("a", "official", "2027-09-12T15:00:00Z", KO, 0.70),
        _pred("b", "provisional", "2027-09-10T10:00:00Z", KO, 0.30), _pred("b", "provisional", "2027-09-12T15:30:00Z", KO, 0.60),
        _pred("b", "provisional", "2027-09-12T16:00:00Z", KO, 0.90, gah=1),                     # not eligible: a game ahead
        _pred("c", "provisional", "2027-09-12T17:00:00Z", KO, 0.80),                            # written at kickoff: never eligible
        {"kind": "window_closed", "role": "primary", "game_id": "d"},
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
    r = PR.prospective_report(entries, games, allow_provisional_fallback=False, primary_tier=True, look=1, n_boot=200)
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
    r = PR.prospective_report(entries, games, allow_provisional_fallback=True, primary_tier=True, look=1, n_boot=100)
    assert r["operationally_incomplete"]
    r0 = PR.prospective_report([], games, allow_provisional_fallback=True, primary_tier=True, look=1, n_boot=100)
    assert r0["primary_all_games"]["correct"] == 0 and r0["covered_games"] is None and r0["primary_all_games"]["label"] == "prospective: REFUTED (operationally incomplete: official coverage below 90%)"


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


def test_timestamps_with_offsets_are_compared_in_utc_and_naive_timestamps_are_refused():
    games = pd.DataFrame({"game_id": ["a", "b"], "kickoff_utc": [KO, KO]})
    entries = [
        _pred("a", "official", "2027-09-12T12:30:00-04:00", KO, 0.7),                          # 16:30 UTC: before kickoff
        _pred("b", "official", "2027-09-12T13:30:00-04:00", KO, 0.7),                          # 17:30 UTC: after kickoff
    ]
    sel = PR.select_entries(entries, games, allow_provisional_fallback=False).set_index("game_id")
    assert sel.loc["a", "source"] == PR.OFFICIAL and sel.loc["b", "source"] == PR.MISSING and not sel["kickoff_changed"].any()
    with pytest.raises(ValueError, match="time zone"):                                          # a naive issued time
        PR.select_entries([_pred("a", "official", "2027-09-12 16:59:00", KO, 0.7)], games, allow_provisional_fallback=False)
    with pytest.raises(ValueError, match="time zone"):                                          # a naive kickoff
        PR.select_entries([], pd.DataFrame({"game_id": ["c"], "kickoff_utc": ["2027-09-12 17:00:00"]}), allow_provisional_fallback=False)


def test_entries_of_another_role_are_refused_not_mixed_in():
    games = pd.DataFrame({"game_id": ["a"], "kickoff_utc": [KO]})
    e = {**_pred("a", "official", "2027-09-12T15:00:00Z", KO, 0.7), "role": "shadow"}
    with pytest.raises(ValueError, match="role"):
        PR.select_entries([e], games, allow_provisional_fallback=False)
    ok = {**e, "role": "primary"}
    assert PR.select_entries([ok], games, allow_provisional_fallback=False).loc[0, "source"] == PR.OFFICIAL


@pytest.mark.parametrize("look,alpha", [(1, 0.02), (2, 0.03)])
def test_the_look_sets_the_one_sided_level_of_the_primary_figure(look, alpha):
    games, entries, p, covered = _season()
    prim = PR.prospective_report(entries, games, allow_provisional_fallback=False, primary_tier=True, look=look, n_boot=200)["primary_all_games"]
    assert prim["alpha_one_sided"] == alpha
    from nflpred.evaluation import straight_up as SU
    assert prim["exact_one_sided_95_lower"] == pytest.approx(SU.clopper_pearson(prim["correct"], prim["n"], alpha, alpha)[0])


# ------------------------------------------------------------------ review rev8 (fresh re-review of the rev6 fixes)
def _exact(n=570, right=392, cover=1.0):
    gid = [f"g{i}" for i in range(n)]
    games = pd.DataFrame({"game_id": gid, "kickoff_utc": [KO] * n, "season": np.repeat([2027, 2028], n // 2 + 1)[:n],
                          "week": np.arange(n) % 18 + 1, "margin": 7.0, "is_playoff": False})
    entries = [_pred(g, "official", "2027-09-12T15:00:00Z", KO, 0.7 if i < right else 0.3) for i, g in enumerate(gid) if i < cover * n]
    return games, entries


def test_the_look_is_required_and_a_bad_look_is_refused():
    games, entries = _exact(40, 30)
    with pytest.raises(TypeError):
        PR.prospective_report(entries, games, allow_provisional_fallback=False, primary_tier=True, n_boot=20)
    with pytest.raises(ValueError, match="look"):
        PR.prospective_report(entries, games, allow_provisional_fallback=False, primary_tier=True, look=3, n_boot=20)


def test_look_1_does_not_call_392_of_570_demonstrated():
    games, entries = _exact()                                       # 68.8%: lower bound 0.654 at alpha 0.05, but 0.646 at the design's 0.02
    prim = PR.prospective_report(entries, games, allow_provisional_fallback=False, primary_tier=True, look=1, n_boot=400)["primary_all_games"]
    assert prim["label"] == "prospective: MET (point estimate only)"


def test_between_looks_the_figure_is_accumulating_with_no_claim():
    games, entries = _exact()
    prim = PR.prospective_report(entries, games, allow_provisional_fallback=False, primary_tier=True, look=None, n_boot=50)["primary_all_games"]
    assert prim["label"] == PR.ACCUMULATING and prim["target_met_point_estimate"] is None


def test_a_shadow_report_never_satisfies_and_low_official_coverage_reaches_the_label():
    games, entries = _exact(570, 420)
    shadow = [{**e, "role": "shadow"} for e in entries]
    lab = PR.prospective_report(shadow, games, allow_provisional_fallback=False, primary_tier=True, look=1, role="shadow", n_boot=50)["primary_all_games"]["label"]
    assert lab.endswith("(does not satisfy the requirement)")
    games, entries = _exact(570, 420, cover=0.8)
    r = PR.prospective_report(entries, games, allow_provisional_fallback=False, primary_tier=True, look=1, n_boot=50)
    assert r["operationally_incomplete"] and "operationally incomplete" in r["primary_all_games"]["label"]


def test_subset_figures_carry_no_claim():
    games, entries, p, covered = _season()
    r = PR.prospective_report(entries, games, allow_provisional_fallback=False, primary_tier=True, look=1, n_boot=50)
    for name in ("covered_games", "official_only"):
        assert r[name]["label"] is None and r[name]["target_met_point_estimate"] is None


def test_a_missing_result_is_refused_and_a_game_listed_twice_is_refused():
    games, entries = _exact(40, 30)
    g2 = games.copy()
    g2["margin"] = pd.array([7] * 39 + [pd.NA], dtype="Int64")
    with pytest.raises(ValueError, match="finite"):
        PR.prospective_report(entries, g2, allow_provisional_fallback=False, primary_tier=True, look=1, n_boot=20)
    with pytest.raises(ValueError, match="more than once"):
        PR.prospective_report(entries, pd.concat([games, games.iloc[:1]]), allow_provisional_fallback=False, primary_tier=True, look=1, n_boot=20)


def test_entries_without_a_role_or_with_a_different_prediction_role_are_refused():
    games = pd.DataFrame({"game_id": ["a"], "kickoff_utc": [KO]})
    e = _pred("a", "official", "2027-09-12T15:00:00Z", KO, 0.7)
    for bad in ({k: v for k, v in e.items() if k != "role"}, {**e, "prediction": {**e["prediction"], "role": "shadow"}}):
        with pytest.raises(ValueError, match="role"):
            PR.select_entries([bad], games, allow_provisional_fallback=False)


def test_a_rescheduled_tie_is_not_counted_among_kickoff_changes():
    games = pd.DataFrame({"game_id": ["a", "b"], "kickoff_utc": ["2027-09-13T00:15:00Z"] * 2, "season": 2027, "week": 1,
                          "margin": [0.0, 3.0], "is_playoff": False})
    entries = [_pred(g, "official", "2027-09-12T15:00:00Z", KO, 0.6) for g in ("a", "b")]
    r = PR.prospective_report(entries, games, allow_provisional_fallback=False, primary_tier=True, look=None, n_boot=20)
    assert r["n_kickoff_changed"] == 1


# ---- hardening ----

def test_malformed_official_entries_raise_value_error():
    games = pd.DataFrame({"game_id": ["a"], "kickoff_utc": [KO]})
    for bad in (None, float("nan")):
        with pytest.raises(ValueError, match="probability"):
            PR.select_entries([_pred("a", "official", "2027-09-12T15:00:00Z", KO, bad)], games, allow_provisional_fallback=False)
    e = _pred("a", "official", "2027-09-12T15:00:00Z", KO, 0.6)
    del e["prediction"]["issued_at"]
    with pytest.raises(ValueError, match="issued_at"):
        PR.select_entries([e], games, allow_provisional_fallback=False)


def test_an_empty_games_frame_is_refused():
    empty = pd.DataFrame({"game_id": [], "kickoff_utc": []})
    with pytest.raises(ValueError, match="no games"):
        PR.select_entries([], empty, allow_provisional_fallback=False)
    with pytest.raises(ValueError, match="no games"):
        PR.prospective_report([], empty, allow_provisional_fallback=False, primary_tier=True, look=1)


def test_retracted_unknown_and_ahead_entries_are_not_eligible():
    games = pd.DataFrame({"game_id": ["a", "b", "c", "d", "e"], "kickoff_utc": [KO] * 5})
    early = "2027-09-12T10:00:00Z"
    entries = [_pred("a", "retracted", early, KO, 0.9), _pred("zzz", "official", early, KO, 0.9),
               _pred("b", "provisional", early, KO, 0.9, gah=None), _pred("c", "provisional", early, KO, 0.9, gah=False, gaa=False)]
    d = _pred("d", "provisional", early, KO, 0.9)
    del d["prediction"]["games_ahead_home"]
    sel = PR.select_entries(entries + [d, _pred("e", "provisional", early, KO, 0.7, gah=0.0, gaa=0.0)], games, allow_provisional_fallback=True).set_index("game_id")
    assert sel.loc[["a", "b", "c", "d"], "source"].eq(PR.MISSING).all()
    assert sel.loc["e", "source"] == PR.FALLBACK and len(sel) == 5                    # unknown id ignored; numeric 0.0 is eligible
