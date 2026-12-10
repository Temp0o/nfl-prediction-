"""Prediction and observation contracts (Phase 2, step 8): types, as-of guards, official/scenario separation. No store exists to test."""
import ast
import dataclasses
import inspect
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from nflpred.data.asof import LeakageError
from nflpred.observations import asof as oasof
from nflpred.observations.schema import Observation
from nflpred.predictions import scenario as scn
from nflpred.predictions import service
from nflpred.predictions.types import (Assumption, ContractError, FactorContribution, OfficialPrediction, ScenarioPrediction,
                                       additive_contributions, canonical_json, require_official)

KICK = datetime(2022, 9, 11, 17, 0, tzinfo=timezone.utc)
CUT = KICK - timedelta(minutes=90)
ROOT = Path(__file__).resolve().parent.parent / "nflpred"


def official(**over):
    kw = dict(game_id="2022_01_AAA_BBB", cutoff="final", cutoff_utc=CUT, kickoff_utc=KICK, max_input_known_at=CUT - timedelta(hours=2),
              model_name="b0_point_in_time", model_version="1", feature_hash="f" * 16, code_commit="abc1234", p_home_win=0.62,
              margin_mean=3.1, margin_sd=13.2, factors=(FactorContribution("elo_diff", 0.4),), degraded=("injury report unavailable at cutoff",))
    kw.update(over)
    return OfficialPrediction.create(**kw)


# ------------------------------------------------------------------ official predictions
def test_official_prediction_is_immutable_hash_identified_and_round_trips_through_json():
    p = official()
    assert p.prediction_id.startswith("off-") and p.is_official and p.verify()
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.p_home_win = 0.99
    blob = json.dumps(p.to_dict(), allow_nan=False)
    back = OfficialPrediction.from_dict(json.loads(blob))
    assert back == p and back.verify()
    assert official().prediction_id == p.prediction_id                       # equal content, equal id (deterministic)
    assert official(p_home_win=0.63).prediction_id != p.prediction_id


def test_a_tampered_record_is_detected():
    d = official().to_dict()
    d["p_home_win"] = 0.9
    with pytest.raises(ContractError, match="altered"):
        OfficialPrediction.from_dict(d)
    forged = dataclasses.replace(official(), p_home_win=0.9)                 # same id, different content
    assert not forged.verify()
    with pytest.raises(ContractError):
        require_official(forged)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.2, float("nan"), float("inf"), None])
def test_probabilities_must_be_strictly_inside_the_unit_interval_and_never_nan(bad):
    with pytest.raises(ContractError):
        official(p_home_win=bad)


def test_missing_margin_information_is_none_not_zero_and_comes_in_pairs():
    p = official(margin_mean=None, margin_sd=None)
    assert p.margin_mean is None and p.margin_sd is None
    with pytest.raises(ContractError):
        official(margin_mean=2.0, margin_sd=None)
    with pytest.raises(ContractError):
        official(margin_mean=2.0, margin_sd=0.0)
    with pytest.raises(ContractError):
        official(margin_mean=float("nan"), margin_sd=10.0)


def test_as_of_guard_inputs_must_be_known_strictly_before_the_cutoff():
    official(max_input_known_at=CUT - timedelta(microseconds=1))
    with pytest.raises(LeakageError):
        official(max_input_known_at=CUT)                                      # equal is not before
    with pytest.raises(LeakageError):
        official(max_input_known_at=KICK)
    with pytest.raises(LeakageError):
        official(cutoff_utc=KICK + timedelta(minutes=1))                      # the cutoff cannot be after kickoff


def test_naive_timestamps_and_unknown_names_are_refused():
    with pytest.raises(ContractError):
        official(cutoff_utc=datetime(2022, 9, 11, 15, 30))
    with pytest.raises(ContractError):
        official(cutoff="late")
    with pytest.raises(ContractError):
        official(evidence_tier="proven")


def test_a_factor_without_a_finite_value_is_refused_not_zero_filled():
    for v in (float("nan"), None):
        with pytest.raises(ContractError):
            FactorContribution("x", v)
    with pytest.raises(ContractError):
        additive_contributions(("a", "b"), (0.5, 0.2), (1.0, None), (0.0, 0.0))


def test_additive_contributions_sum_exactly_to_the_model_difference():
    names, coef, x, ref = ("elo_diff", "rest_diff", "qb"), (0.004, 0.03, 0.2), (120.0, -2.0, 0.5), (0.0, 0.0, 0.1)
    f = additive_contributions(names, coef, x, ref)
    z = lambda v: sum(c * vi for c, vi in zip(coef, v))
    assert sum(c.value for c in f) == pytest.approx(z(x) - z(ref), abs=1e-12)
    assert [c.name for c in f] == list(names)


def test_canonical_json_is_order_independent_and_rejects_nan():
    assert canonical_json({"b": 1, "a": [1, 2]}) == canonical_json({"a": [1, 2], "b": 1})
    with pytest.raises(ValueError):
        canonical_json({"a": float("nan")})


# ------------------------------------------------------------------ scenarios are a different thing
COEF = {"elo_diff": 0.004, "qb_exp_value_diff": 0.3}
INPUTS = {"elo_diff": 40.0, "qb_exp_value_diff": 0.1, "unused": 1.0}


def test_a_scenario_is_a_different_type_with_its_own_prefix_and_label_and_never_passes_as_official():
    base = official()
    s = scn.run_scenario(base, INPUTS, COEF, {"qb_exp_value_diff": -0.9}, {"qb_exp_value_diff": "starter ruled out"})
    assert isinstance(s, ScenarioPrediction) and not isinstance(s, OfficialPrediction)
    assert s.scenario_id.startswith("scn-") and not s.is_official and "not a forecast" in s.label.lower() and s.verify()
    assert s.base_prediction_id == base.prediction_id and s.base_p_home_win == base.p_home_win
    with pytest.raises(TypeError):
        require_official(s)
    with pytest.raises(ContractError):                                        # cannot be forged by relabelling an id
        OfficialPrediction.from_dict({**s.to_dict(), "prediction_id": s.scenario_id})
    with pytest.raises(ContractError):
        dataclasses.replace(s, scenario_id="off-" + "0" * 20)
    assert ScenarioPrediction.from_dict(json.loads(json.dumps(s.to_dict()))) == s


def test_scenario_arithmetic_is_exact_and_leaves_the_official_prediction_untouched():
    base = official()
    before = base.to_dict()
    s = scn.run_scenario(base, INPUTS, COEF, {"qb_exp_value_diff": -0.9, "elo_diff": 10.0})
    assert base.to_dict() == before and base.verify()
    logit = lambda p: math.log(p / (1 - p))
    assert logit(s.p_home_win) - logit(base.p_home_win) == pytest.approx(0.3 * (-1.0) + 0.004 * (-30.0), abs=1e-12)
    assert sum(f.value for f in s.factors) == pytest.approx(logit(s.p_home_win) - logit(s.base_p_home_win), abs=1e-12)
    assert [a.key for a in s.assumptions] == ["elo_diff", "qb_exp_value_diff"]            # deterministic order
    assert s.p_home_win < base.p_home_win


def test_scenarios_refuse_missing_unused_and_nonfinite_inputs_and_empty_changes():
    base = official()
    with pytest.raises(ContractError, match="missing"):
        scn.run_scenario(base, {**INPUTS, "qb_exp_value_diff": None}, COEF, {"qb_exp_value_diff": 0.0})
    with pytest.raises(ContractError, match="does not use"):
        scn.run_scenario(base, INPUTS, COEF, {"unused": 3.0})
    with pytest.raises(ContractError):
        scn.run_scenario(base, INPUTS, COEF, {"elo_diff": float("nan")})
    with pytest.raises(ContractError):
        scn.run_scenario(base, INPUTS, COEF, {})
    with pytest.raises(TypeError):
        scn.run_scenario(scn.run_scenario(base, INPUTS, COEF, {"elo_diff": 0.0}), INPUTS, COEF, {"elo_diff": 1.0})   # a scenario cannot be the base of a scenario


def test_scenario_function_has_no_handle_to_any_store():
    params = set(inspect.signature(scn.run_scenario).parameters)
    assert params == {"base", "base_inputs", "coef", "changes", "notes"}


# ------------------------------------------------------------------ architecture: separation and no store
FORBIDDEN_IN_CONTRACTS = {"open", "exec", "eval", "__import__"}
FORBIDDEN_ATTRS = {"write_text", "write_bytes", "to_parquet", "to_csv", "to_sql", "connect", "unlink", "mkdir", "dump", "dumps_to_file"}
FORBIDDEN_MODULES = ("sqlite3", "pathlib", "os", "shutil", "tempfile", "pickle", "requests", "urllib", "http", "sqlalchemy", "fastapi", "flask",
                     "ollama", "streamlit", "nflpred.data", "nflpred.tracking", "nflpred.cli")


def _tree(p):
    return ast.parse(p.read_text())


def _imports(p):
    out = set()
    for n in ast.walk(_tree(p)):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            out.add(("." * n.level) + (n.module or ""))
    return out


CONTRACT_FILES = sorted((ROOT / "predictions").glob("*.py")) + sorted((ROOT / "observations").glob("*.py"))


def contract_violations(path) -> list[str]:
    tree = _tree(path)
    bad = []
    calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    bad += [f"calls {c}" for c in sorted(calls & FORBIDDEN_IN_CONTRACTS)]
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    bad += [f"touches .{a}" for a in sorted(attrs & FORBIDDEN_ATTRS)]
    for imp in _imports(path):
        bare = imp.lstrip(".")
        if imp.startswith(".."):
            bare = "nflpred." + bare
        if bare.startswith("nflpred.data"):
            if bare != "nflpred.data.asof":
                bad.append(f"imports {imp}: contracts may use only the LeakageError type from data.asof")
        elif any(bare == m or bare.startswith(m + ".") for m in FORBIDDEN_MODULES):
            bad.append(f"imports {imp}")
    return bad


@pytest.mark.parametrize("path", CONTRACT_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_contract_modules_have_no_io_no_store_and_no_application_imports(path):
    assert contract_violations(path) == []


@pytest.mark.parametrize("src", [
    "f = open('x', 'w')\n", "import sqlite3\n", "from pathlib import Path\n", "from ..data.pregame import PregameData\n",
    "def f(p):\n    p.write_text('x')\n", "import fastapi\n", "import ollama\n", "from ..tracking import write_record\n",
])
def test_the_contract_guard_can_fail(tmp_path, src):
    f = tmp_path / "m.py"
    f.write_text(src)
    assert contract_violations(f), src


def test_the_scenario_module_cannot_reach_official_construction_or_the_service():
    imp = _imports(ROOT / "predictions" / "scenario.py")
    assert not any(i.endswith("service") for i in imp)
    names = {n.attr for n in ast.walk(_tree(ROOT / "predictions" / "scenario.py")) if isinstance(n, ast.Attribute)}
    assert "create" in names                                                         # it builds scenarios...
    src = (ROOT / "predictions" / "scenario.py").read_text()
    assert "OfficialPrediction.create" not in src and "OfficialPrediction(" not in src        # ...and never official predictions


def test_official_types_do_not_import_the_scenario_module():
    assert not any(i.endswith("scenario") for i in _imports(ROOT / "predictions" / "types.py"))


def test_service_contract_is_signatures_only_and_names_no_probability_producing_assistant():
    src = (ROOT / "predictions" / "service.py").read_text()
    assert issubclass(service.PredictionService, object) and "Protocol" in src
    funcs = [n for n in ast.walk(_tree(ROOT / "predictions" / "service.py")) if isinstance(n, ast.FunctionDef)]
    assert funcs and all(isinstance(f.body[0], ast.Expr) and isinstance(f.body[0].value, ast.Constant) and f.body[0].value.value is Ellipsis for f in funcs)
    assert {f.name for f in funcs} == {"predict_official", "explain", "what_if", "submit_observation"}


# ------------------------------------------------------------------ observations
def obs(i, kind="injury_status", value="OUT", entered=CUT - timedelta(hours=5), stated=None, source="user", verification="user_verified",
        team="AAA", player="00-0001"):
    return Observation(obs_id=f"obs-{i}", kind=kind, game_id="2022_01_AAA_BBB", team=team, player_id=player, value=value, source=source,
                       entered_at=entered, stated_known_at=stated, verification=verification)


def test_observation_schema_rules():
    with pytest.raises(ContractError):
        obs(1, value="DEAD")
    with pytest.raises(ContractError):
        obs(1, value=float("nan"), kind="weather")
    with pytest.raises(ContractError):
        Observation(obs_id="x-1", kind="other", game_id=None, team=None, player_id=None, value=None, source="user", entered_at=CUT)
    with pytest.raises(ContractError):
        obs(1, source="llm_extracted", verification="user_verified")                     # a model cannot vouch for itself
    with pytest.raises(ContractError):
        Observation(obs_id="obs-1", kind="injury_status", game_id=None, team=None, player_id=None, value="OUT", source="user", entered_at=CUT)
    with pytest.raises(ContractError):
        obs(1, entered=datetime(2022, 9, 11, 10, 0))                                     # naive timestamp
    assert Observation(obs_id="obs-9", kind="weather", game_id="g", team=None, player_id=None, value=None, source="user", entered_at=CUT).value is None


def test_effective_availability_is_the_later_of_entry_and_the_users_claim():
    early_claim = obs(1, entered=CUT + timedelta(hours=1), stated=CUT - timedelta(hours=10))
    late_claim = obs(2, entered=CUT - timedelta(hours=3), stated=CUT + timedelta(hours=1))
    assert oasof.effective_known_at(early_claim) == CUT + timedelta(hours=1)             # claiming it was known earlier does not help
    assert oasof.effective_known_at(late_claim) == CUT + timedelta(hours=1)              # a later claim delays availability
    use, out = oasof.partition([early_claim, late_claim], CUT, purpose="scenario")
    assert not use and {e.obs_id for e in out} == {"obs-1", "obs-2"} and all("strictly before" in e.reason for e in out)


def test_boundary_strictly_before_and_deterministic_order():
    a, b, c = obs("a", entered=CUT - timedelta(seconds=1)), obs("b", entered=CUT), obs("c", entered=CUT - timedelta(hours=1))
    use, out = oasof.partition([a, b, c], CUT, purpose="official")
    assert [o.obs_id for o in use] == ["obs-c", "obs-a"] and [e.obs_id for e in out] == ["obs-b"]
    with pytest.raises(LeakageError):
        oasof.assert_all_known_before([a, b], CUT)
    oasof.assert_all_known_before([a, c], CUT)


def test_unverified_and_llm_observations_never_enter_an_official_prediction_but_may_enter_a_scenario():
    unver = obs(1, verification="unverified")
    llm = obs(2, source="llm_extracted", verification="unverified")
    ok = obs(3, verification="source_verified", source="official_feed")
    use_o, out_o = oasof.partition([unver, llm, ok], CUT, purpose="official")
    assert [o.obs_id for o in use_o] == ["obs-3"] and {e.obs_id for e in out_o} == {"obs-1", "obs-2"}
    use_s, out_s = oasof.partition([unver, llm, ok], CUT, purpose="scenario")
    assert len(use_s) == 3 and not out_s
    with pytest.raises(ValueError):
        oasof.partition([ok], CUT, purpose="whatever")


def test_no_observation_means_unknown_not_healthy():
    assert oasof.injury_state([], "AAA", "00-0001", CUT) == "UNKNOWN"
    late = obs(1, entered=CUT + timedelta(minutes=1), value="HEALTHY")
    assert oasof.injury_state([late], "AAA", "00-0001", CUT) == "UNKNOWN"                 # not yet known: still unknown
    unverified = obs(2, value="OUT", verification="unverified")
    assert oasof.injury_state([unverified], "AAA", "00-0001", CUT) == "UNKNOWN"
    assert oasof.injury_state([unverified], "AAA", "00-0001", CUT, purpose="scenario") == "OUT"
    first, second = obs(3, value="QUESTIONABLE", entered=CUT - timedelta(hours=9)), obs(4, value="OUT", entered=CUT - timedelta(hours=2))
    assert oasof.injury_state([second, first], "AAA", "00-0001", CUT) == "OUT"            # the latest usable report wins
    assert oasof.injury_state([first, second], "BBB", "00-0001", CUT) == "UNKNOWN"        # a different team's report does not leak across


def test_submitting_observations_cannot_create_or_change_a_forecast():
    """Observations feed future predictions only through their availability; they carry no probability field at all."""
    names = {f.name for f in dataclasses.fields(Observation)}
    assert not names & {"p_home_win", "probability", "margin_mean", "prediction_id"}
