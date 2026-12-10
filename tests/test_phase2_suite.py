"""Step 5d: the screening suite on a synthetic league with planted truth, placebo runs, guards, records."""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from nflpred.config import Paths, load_config
from nflpred.evaluation import phase2_suite as S
from nflpred.features.availability import ScoreRule
from nflpred.features.config import load_phase2_config
from nflpred.models import game_model as G

FAMILY = ("F1_score_ridge", "F2_epa_ratings", "F4_explosive_rates", "F5_sack_rates", "F8_context_additions")


@pytest.fixture(scope="module")
def p2():
    return load_phase2_config()


@pytest.fixture
def cfg(tmp_path):
    base = load_config()
    paths = Paths(root=base.paths.root, data=tmp_path / "data", store=tmp_path / "store", runs=tmp_path / "runs", experiments=tmp_path / "exp")
    return dataclasses.replace(base, paths=paths)


def toy(score_signal=True, epa_signal=False, seed=3, seasons=range(2003, 2022), per=300, early_noise=0.0):
    """Margin = 5*strength + noise. elo_diff sees strength weakly. F1's column sees it strongly when score_signal; F2's columns when epa_signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        n = per
        strength = rng.normal(0, 1, n)
        margin = np.rint(5 * strength + rng.normal(0, 12, n))
        d = {"game_id": [f"{s}_{i}" for i in range(n)], "season": s, "week": 1 + np.arange(n) % 17,
             "elo_diff": 8 * strength + rng.normal(0, 25, n) + early_noise * rng.normal(0, 40, n),
             "rest_diff": rng.integers(-3, 4, n).astype(float), "neutral_site": 0.0, "is_playoff": 0.0,
             "div_game": rng.integers(0, 2, n).astype(float), "indoor_prior": rng.random(n),
             "score_margin_edge": (strength if score_signal else 0) + rng.normal(0, 0.7, n),
             "pass_epa_edge": (strength if epa_signal else 0) + rng.normal(0, 0.7, n), "rush_epa_edge": rng.normal(0, 1, n),
             "pass_explosive_edge": rng.normal(0, 1, n), "rush_explosive_edge": rng.normal(0, 1, n), "sack_rate_edge": rng.normal(0, 1, n),
             "margin": margin, "home_win": (margin > 0).astype(float), "tie": (margin == 0).astype(float)}
        for c in G.GROUP_FEATURES["context_additions"]:
            d[c] = rng.normal(0, 1, n)
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def frame_fn_for(df_final, df_early=None):
    def fn(cutoff, rule):
        return (df_final if cutoff == "final" or df_early is None else df_early), f"toy-{cutoff}"
    return fn


# ------------------------------------------------------------------ planted truth
def test_signal_passes_screening_and_is_kept_noise_is_not(cfg, p2):
    res = S.run_screening(cfg, p2, frame_fn_for(toy()), family=FAMILY, log=False, secondary=False)
    assert res["passed_screening"] == ["F1_score_ridge"] and res["kept"] == ["F1_score_ridge"]
    t = res["tune"].table
    assert (t["ci_sim_high"] - t["ci_sim_low"] > t["ci_ind_high"] - t["ci_ind_low"]).all()      # simultaneous intervals are wider
    assert res["tune"].family.crit > 1.96
    assert (t.loc[[f for f in FAMILY if f != "F1_score_ridge"], "pass"] == False).all()          # noqa: E712
    assert res["tune"].n_games > 1500 and set(res["tune"].per_season.columns) == {str(s) for s in range(2009, 2016)}


def test_confirm_window_scores_only_groups_that_passed(cfg, p2, monkeypatch):
    seen = []
    real = S.authorize_window
    monkeypatch.setattr(S, "authorize_window", lambda c, p, window, reason, **k: (seen.append(window), real(c, p, window, reason, **k))[1])
    res = S.run_screening(cfg, p2, frame_fn_for(toy()), family=FAMILY, log=False, secondary=False)
    assert set(seen) == {"tune", "confirm"}                                    # never validation, contaminated or live
    assert list(res["confirm"].table.index) == ["F1_score_ridge"]


def test_nothing_passing_means_the_confirm_window_is_never_scored(cfg, p2, monkeypatch):
    seen = []
    real = S.authorize_window
    monkeypatch.setattr(S, "authorize_window", lambda c, p, window, reason, **k: (seen.append(window), real(c, p, window, reason, **k))[1])
    res = S.run_screening(cfg, p2, frame_fn_for(toy(score_signal=False)), family=FAMILY, log=False, secondary=False)
    assert res["passed_screening"] == [] and res["kept"] == [] and "confirm" not in res and set(seen) == {"tune"}


@pytest.mark.parametrize("seed", range(6))
def test_placebo_outcomes_keep_nothing(cfg, p2, seed):
    res = S.run_screening(cfg, p2, frame_fn_for(toy(seed=seed + 10)), family=FAMILY, log=False, secondary=False, placebo_seed=seed)
    assert res["placebo"] and res["kept"] == []


def test_permute_labels_keeps_marginals_and_breaks_association():
    df = toy(per=800)
    p = S.permute_labels(df, 5)
    for s, g in df.groupby("season"):
        assert np.array_equal(np.sort(g["margin"].to_numpy()), np.sort(p.loc[g.index, "margin"].to_numpy()))
    assert abs(np.corrcoef(p["margin"], p["score_margin_edge"])[0, 1]) < 0.05 < abs(np.corrcoef(df["margin"], df["score_margin_edge"])[0, 1])
    assert ((p["margin"] > 0).astype(float) == p["home_win"]).all()
    q = S.permute_labels(df.sample(frac=1.0, random_state=1), 5).set_index("game_id")["margin"]   # same games, other row order: same permutation
    assert (q.reindex(p["game_id"]).to_numpy() == p["margin"].to_numpy()).all()


# ------------------------------------------------------------------ the EPA-instrument policy (R1)
def test_epa_group_without_score_support_is_flagged_not_corroborated(cfg, p2):
    res = S.run_screening(cfg, p2, frame_fn_for(toy(score_signal=False, epa_signal=True)), family=FAMILY, log=False, secondary=False)
    assert "F2_epa_ratings" in res["kept"] and "F1_score_ridge" not in res["passed_screening"]
    assert res["corroboration"]["score_counterpart_kept"] is False
    md = S.render_markdown(res, p2)
    assert "NOT corroborated" in md and "instrument_lookahead_possible" in md


def test_epa_group_with_score_support_may_be_called_demonstrated(cfg, p2):
    res = S.run_screening(cfg, p2, frame_fn_for(toy(score_signal=True, epa_signal=True)), family=FAMILY, log=False, secondary=False)
    assert {"F1_score_ridge", "F2_epa_ratings"} <= set(res["kept"]) and res["corroboration"]["score_counterpart_kept"]
    assert "eligible to be called 'demonstrated'" in S.render_markdown(res, p2)


# ------------------------------------------------------------------ guards
def test_the_declared_family_cannot_be_run_partially(cfg, p2):
    S.require_complete_family(p2.screening_family)                                  # all ten declared groups exist since step 6
    with pytest.raises(S.FamilyIncomplete):
        S.run_screening(cfg, p2, frame_fn_for(toy()), family=FAMILY + ("F99_nonexistent",), log=False)
    with pytest.raises(S.FamilyIncomplete):
        S.require_complete_family(("F1_score_ridge", "F99_nonexistent"))


def test_models_must_be_scored_on_identical_games(cfg, p2):
    df = toy()
    w = S.walk_models(df, {S.BASE: G.b0(), "x": G.with_groups("sack_rates")}, "tune", cfg, p2, "unit test", regression=False)
    w.cls["x"] = w.cls["x"].iloc[1:].reset_index(drop=True)
    with pytest.raises(ValueError, match="identical game sets"):
        S.logloss_diffs(w.cls, S.BASE, ["x"])


def test_validation_and_contaminated_windows_are_not_reachable_from_the_suite(cfg, p2):
    from nflpred.evaluation.phase2_splits import Phase2ScopeError
    with pytest.raises(Phase2ScopeError):
        S.walk_models(toy(), {S.BASE: G.b0()}, "contaminated", cfg, p2, "should be refused")


# ------------------------------------------------------------------ records, counter, secondary analyses, report
def test_records_variants_counter_and_secondary_outputs(cfg, p2):
    df_final = toy()
    df_early = toy(early_noise=1.0)                                             # early cutoff = noisier Elo
    res = S.run_screening(cfg, p2, frame_fn_for(df_final, df_early), family=FAMILY, log=True, secondary=True)
    recs = sorted((cfg.paths.experiments / "phase2" / "runs").glob("*.json"))
    assert len(recs) == len(res["run_records"]) == (1 + len(FAMILY)) + (1 + len(res["passed_screening"]))
    r = json.loads(recs[0].read_text())
    assert r["kind"] == "phase2_ladder" and r["independent_of_market"] and r["phase2_config_hash"] == p2.hash() and r["frame_hash"] == "toy-final"
    assert (cfg.paths.runs / "phase2" / r["predictions_file"]).exists()
    # variants: K comparisons + B0 + the groups taken to confirmation
    assert res["variants_total_logged"] == len(FAMILY) + 1 + len(res["passed_screening"])
    ev = res["early_vs_final_tune"]
    assert ev.loc[S.BASE, "early_minus_final"] > 0                              # the noisier early information costs log loss
    sens = res["score_delay_sensitivity"]
    assert sens.index.names == ["score_rule", "model"] and {"phase1", "game_end_plus_0h", "game_end_plus_6h", "game_end_plus_12h"} <= set(sens.index.get_level_values(0))
    md = S.render_markdown(res, p2)
    assert "simultaneous" in md and "Cumulative variants logged" in md and "Early cutoff" in md


def test_total_variants_accumulates_across_runs(cfg, p2):
    S.log_variants(cfg, {"stage": "a", "n_variants": 3})
    S.log_variants(cfg, {"stage": "b", "n_variants": 4})
    assert S.total_variants(cfg) == 7
