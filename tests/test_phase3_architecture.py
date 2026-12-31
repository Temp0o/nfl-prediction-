"""Architecture guards for the Phase 3 modules (AST scans, no data needed)."""
import ast
from pathlib import Path

import pytest

from test_phase2_architecture import imports, names

ROOT = Path(__file__).resolve().parent.parent / "nflpred"
PURE = ["status.py", "guard.py", "artifact.py", "engine.py", "types.py"]
SERVING = sorted((ROOT / "serving").glob("*.py"))
LIBRARY = [ROOT / "predictions" / n for n in PURE] + SERVING + [ROOT / "features" / "provenance.py", ROOT / "models" / "live_b0.py",
                                                                   ROOT / "models" / "live_f1.py", ROOT / "phase3_config.py", ROOT / "serving_config.py"]
SCORING = ("splits", "phase2_splits", "walkforward", "runner", "bootstrap", "promotion", "authorize", "metrics", "calibration", "compare",
           "baseline_suite", "rating_study", "qb_study", "multiplicity", "leakage")
B0_PATH = [ROOT / "serving" / "extract.py", ROOT / "serving" / "runner.py", ROOT / "models" / "live_b0.py", ROOT / "predictions" / "engine.py",
           ROOT / "predictions" / "artifact.py", ROOT / "predictions" / "status.py", ROOT / "predictions" / "guard.py"]
LEDGER_MODULES = {"ledger.py", "issue.py", "audit.py", "shadow_status.py", "windows.py"}


def test_the_pure_prediction_modules_are_in_the_phase2_io_free_scan():
    """tests/test_phase2_contracts.py forbids file/network/db access in every nflpred/predictions/*.py; make sure these modules are inside that scan."""
    scanned = {p.name for p in (ROOT / "predictions").glob("*.py")}
    assert set(PURE) <= scanned


def test_pure_modules_do_no_io_and_need_no_scikit_learn():
    for n in PURE:
        p = ROOT / "predictions" / n
        imp = imports(p)
        assert not any(i.split(".")[0] in ("sklearn", "pandas", "sqlite3", "pathlib", "os", "shutil", "tempfile", "pickle", "requests", "urllib") for i in imp), (n, imp)
        calls = {c.func.id for c in ast.walk(ast.parse(p.read_text())) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
        assert not calls & {"open", "exec", "eval", "__import__", "print"}, (n, calls)


def test_library_code_is_not_coupled_to_the_cli_and_never_prints():
    for p in LIBRARY:
        imp = imports(p)
        assert not any("cli" in i.split(".")[-1] or i == "argparse" for i in imp), f"{p.name} imports the CLI machinery"
        tree = ast.parse(p.read_text())
        assert "print" not in {c.func.id for c in ast.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}, f"{p.name} prints"
        assert not any(isinstance(n, ast.Attribute) and n.attr == "exit" for n in ast.walk(tree)), f"{p.name} exits"


def test_serving_and_fitting_code_cannot_reach_scoring_windows_or_market_data():
    """S1 fits and reports; it must not be able to authorise a reserved window, run a walk-forward, bootstrap, or read market tables."""
    for p in SERVING + [ROOT / "models" / "live_b0.py", ROOT / "predictions" / "engine.py"]:
        imp = imports(p)
        sibling = {".runner"} if p.parent.name == "serving" else set()          # serving/runner.py is the orchestration module, not evaluation.runner
        bad = [i for i in imp if (i.split(".")[-1] in SCORING and i not in sibling) or ".splits" in i or "walkforward" in i or "promotion" in i
               or "lockbox" in i]
        assert not bad, f"{p.name} imports {bad}"
        n = names(p)
        assert not n & {"authorize", "authorize_window", "Splits", "walk_forward", "walk_forward_regression", "research_table"}, p.name
        src = p.read_text().lower()
        assert "market_game_lines" not in src and "spread_line" not in src and "moneyline" not in src, f"{p.name} touches market data"


def test_only_the_serving_ledger_modules_know_about_ledgers():
    """S2 (approved): the ledger lives in nflpred/serving. No pure prediction module and no other serving module mentions one."""
    for p in SERVING:
        mentions = [x for x in names(p) | imports(p) if "ledger" in x.lower()]
        assert (p.name in LEDGER_MODULES) or not mentions, (p.name, mentions)
    for p in (ROOT / "predictions").glob("*.py"):
        assert not [x for x in names(p) | imports(p) if "ledger" in x.lower()], p.name
    assert (ROOT / "serving" / "ledger.py").exists() and not (ROOT / "predictions" / "ledger.py").exists()


def test_the_b0_path_cannot_reach_the_shadow_model():
    """B0's modules do not import, name or mention the shadow model, its rating, or anything role-specific to it."""
    for p in B0_PATH:
        imp = imports(p)
        assert not [i for i in imp if "shadow" in i or "live_f1" in i], (p.name, imp)
        src = p.read_text().lower()
        for token in ("shadow_f1", "live_f1", "score_ridge", "score_margin", "f1_", "build_f1"):
            assert token not in src, f"{p.name} mentions {token!r}"


def test_serving_code_scores_nothing():
    """Serving imports no metric or scoring module and names no scoring function; outcomes are never read to judge a prediction."""
    banned = {"logloss_per_game", "brier_per_game", "correct_per_game", "reliability_table", "expected_calibration_error", "rmse", "mae",
              "log_loss", "brier_score_loss", "accuracy_score", "roc_auc_score", "paired_bootstrap", "bootstrap_ci"}
    for p in SERVING + [ROOT / "cli_predict.py"]:
        assert not (names(p) & banned), (p.name, names(p) & banned)
        bad = [i for i in imports(p) if i.split(".")[-1] in ("metrics", "calibration", "bootstrap", "compare")]
        assert not bad, (p.name, bad)


def test_the_cli_has_no_clock_option_and_show_never_names_the_shadow():
    import inspect

    import nflpred.cli_predict as cp
    src = inspect.getsource(cp.register)
    assert not any(f in src for f in ("--now", "--time", "--clock", "--issued", "--as-of", "--date", "--at"))
    assert "shadow" not in inspect.getsource(cp.cmd_show).lower()


def test_the_artifact_never_imports_the_fitting_code():
    imp = imports(ROOT / "predictions" / "artifact.py")
    assert not any("models" in i or "evaluation" in i for i in imp)


def test_features_provenance_respects_the_feature_rules():
    n = names(ROOT / "features" / "provenance.py")
    assert "research_table" not in n and "attach_labels" not in n and "oracle_starters" not in n


# ---------------------------------------------------------------------------------------------- S3 / S4 modules
S3_MODELING = [ROOT / "models" / "joint.py", ROOT / "features" / "team_points.py"]
S4_EVALUATION = ["distribution.py", "phase3_splits.py", "market.py", "phase3_placebo.py", "independent.py"]


def _every_py(*dirs):
    return [p for d in dirs for p in sorted((ROOT / d).rglob("*.py"))]


def _every_nflpred_py():
    return sorted(ROOT.rglob("*.py"))


def test_only_the_report_driver_may_reach_the_market_reader_and_none_of_the_modeling_code_can():
    """The market is a benchmark, never an input (plan 7.1 / 8). No module under models/, features/, predictions/, serving/, observations/ or data/, and no CLI module,
    may import evaluation.market, name its functions, or read the market tables; the sole reader is evaluation/market.py and the only importer is the report driver
    (phase3_report.py, which runs after every model number exists): the study module (phase3_suite.py) cannot import it."""
    for p in _every_py("models", "features", "predictions", "serving", "observations") + sorted(ROOT.glob("cli*.py")):
        imp = imports(p)
        assert not any(i.split(".")[-1] == "market" for i in imp), f"{p.relative_to(ROOT)} imports the market reader"
        assert not any("combined" in i.split(".") or "market" in i.split(".") for i in imp), f"{p.relative_to(ROOT)} imports a track that has seen the betting line"
        assert not names(p) & {"load_market", "market_forecasts", "devig_home_win", "american_to_prob"}, p.name
        src = p.read_text()
        assert "market_game_lines" not in src and "MARKET_LINES" not in src, f"{p.relative_to(ROOT)} touches the market table"
    importers = [p.relative_to(ROOT).as_posix() for p in _every_nflpred_py() if p.name != "market.py" and any(i.split(".")[-1] == "market" for i in imports(p))]
    # Two exceptions, added with the separate market-informed track the owner asked for on 2026-12-31: the track itself, and the page that shows its saved files next to the football ones.
    # A third, the same day and also at the owner's request: the combined option, which mixes the saved line forecast with the saved football forecast.
    assert set(importers) <= {"evaluation/phase3_report.py", "market/live.py", "combined/live.py", "ui/page.py"}, importers
    assert {p.relative_to(ROOT).as_posix() for p in _every_nflpred_py() if any("combined" in i.split(".") for i in imports(p))} <= {"ui/page.py", "combined/live.py"}, "only the page may read the combined option"
    assert not any("market" in i or "combined" in i for i in imports(ROOT / "ui" / "forward.py") | imports(ROOT / "live" / "run.py")), "the football forecasts and the routine that makes them stay clear of it"
    table_readers = [p.relative_to(ROOT).as_posix() for p in _every_nflpred_py() if "MARKET_LINES" in p.read_text() or "market_game_lines" in p.read_text()]
    assert set(table_readers) <= {"evaluation/market.py", "data/tables/dims.py", "data/build.py", "data/validate.py"} | {r for r in table_readers if r.startswith("data/")}, table_readers


def test_the_joint_model_and_t1_are_pure_and_do_not_know_the_shadow_ledger_scoring_or_market():
    for p in S3_MODELING:
        imp = imports(p)
        assert not any(i.split(".")[0] in ("sklearn", "sqlite3", "pathlib", "os", "shutil", "tempfile", "pickle", "requests", "urllib", "scipy") for i in imp), (p.name, imp)
        assert not any(i.split(".")[-1] in SCORING or ".splits" in i or "walkforward" in i or "lockbox" in i for i in imp), (p.name, imp)
        calls = {c.func.id for c in ast.walk(ast.parse(p.read_text())) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
        assert not calls & {"open", "exec", "eval", "__import__", "print"}, (p.name, calls)
        low = p.read_text().lower()
        assert not any(w in low for w in ("shadow", "ledger", "f1_score", "spread_line", "moneyline", "market_game_lines")), p.name


def test_new_dependencies_are_not_introduced_by_the_phase3_evaluation_modules():
    allowed = {"__future__", "math", "dataclasses", "statistics", "typing", "json", "os", "pathlib", "datetime", "hashlib", "hmac", "itertools", "collections", "fcntl", "subprocess", "numpy", "pandas", "nflpred"}    # stdlib or already-declared only
    for n in S4_EVALUATION:
        p = ROOT / "evaluation" / n
        top = {i.lstrip(".").split(".")[0] if not i.startswith(".") else "nflpred" for i in imports(p)}
        assert top <= allowed, (n, top - allowed)


def _calls(tree):
    out = []
    for c in ast.walk(tree):
        if isinstance(c, ast.Call):
            f = c.func
            out.append((f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""), c.lineno))
    return out


def test_the_window_authoriser_returns_its_token_only_after_the_chained_log_line_is_written():
    tree = ast.parse((ROOT / "evaluation" / "phase3_splits.py").read_text())
    for name, writes in (("authorize", "append"), ("authorize_descriptive", "append")):
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        calls = _calls(fn)
        returns = [r for r in ast.walk(fn) if isinstance(r, ast.Return)]
        assert len(returns) == 1, (name, len(returns))                                    # one way out, and it is the last statement
        ret = returns[0]
        assert isinstance(ret.value, ast.Call) and getattr(ret.value.func, "id", "") == "_mint", name
        mint_line = ret.lineno
        append_lines = [ln for c, ln in calls if c == writes]
        assert append_lines and max(append_lines) < mint_line, (name, calls)              # the log line is written, flushed and fsynced inside `append` before `_mint`
        door = [ln for c, ln in calls if c in ("authorize_phase2",)] if name == "authorize" else [ln for c, ln in calls if c == "authorize"]
        assert door and max(door) < max(append_lines), (name, calls)                       # the underlying Phase 0/2 token is requested before the log line, never handed out before it
    wl = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WindowLog")
    app = next(n for n in wl.body if isinstance(n, ast.FunctionDef) and n.name == "append")
    inner = [c for c, _ in _calls(app)]
    assert "flush" in inner and "fsync" in inner and inner.index("fsync") > inner.index("flush")


DOOR_CALLS = {"authorize_window", "authorize_phase2", "authorize"}
PHASE23_DOOR_MODULES = {"evaluation/qb_study.py", "evaluation/rating_study.py", "evaluation/baseline_suite.py", "evaluation/phase2_suite.py", "evaluation/phase2_splits.py"}
PHASE3_DOOR_MODULES = {"evaluation/phase3_splits.py", "evaluation/phase3_suite.py"}


def test_every_module_that_can_mint_a_scoring_token_is_known_and_no_phase3_consumer_uses_a_phase0_or_phase2_door():
    """F1: a Phase 0 / Phase 2 token cannot reach a Phase 3 consumer (they demand `Phase3Scored`), and the set of modules that can mint ANY token is pinned, so a new
    door cannot appear unreviewed. The Phase 2 modules in the allow-list pre-date Phase 3 and are not modified by it (they are named in the plan as carry-forward)."""
    minting = set()
    for p in _every_nflpred_py():
        tree = ast.parse(p.read_text())
        rel = p.relative_to(ROOT).as_posix()
        for c, _ in _calls(tree):
            if c in DOOR_CALLS:
                minting.add(rel)
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("ScoredSeasons", "Phase3Scored", "PoolSeasons") and rel not in ("evaluation/splits.py", "evaluation/phase3_splits.py"):
                minting.add(rel + " (constructs a token)")
    minting.discard("evaluation/splits.py")
    assert minting == PHASE23_DOOR_MODULES | PHASE3_DOOR_MODULES, sorted(minting ^ (PHASE23_DOOR_MODULES | PHASE3_DOOR_MODULES))
    # the Phase 3 evaluation modules never name a Phase 0 / Phase 2 door
    for n in ("phase3_suite.py", "phase3_report.py", "market.py", "distribution.py", "independent.py", "phase3_placebo.py"):
        p = ROOT / "evaluation" / n
        assert not names(p) & {"authorize_window", "Splits", "legacy_reproduction", "ScoredSeasons"}, n
        assert not [i for i in imports(p) if i.split(".")[-1] in ("phase2_splits", "splits") and not i.endswith("phase3_splits")], n
        assert "legacy_reproduction" not in p.read_text(), n
    # the modeling, prediction, serving and observation code cannot reach any door
    for other in _every_py("models", "features", "predictions", "serving", "observations"):
        t = other.read_text()
        assert "authorize_window" not in t and "authorize_phase2" not in t and "ScoredSeasons(" not in t and "Phase3Scored" not in t, other.name


def test_the_released_joint_flag_is_true_only_inside_evaluation_and_serving_never_sees_the_family_classes():
    """Release gate (plan 6.4): H/A and joint outputs are `Withheld` unless `joint_released=True`; only evaluation code (which builds released distributions internally to
    score J1-J4) may pass True, and no serving, prediction or observation module touches the distribution machinery at all."""
    for p in _every_nflpred_py():
        rel = p.relative_to(ROOT).as_posix()
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.keyword) and n.arg == "joint_released" and isinstance(n.value, ast.Constant) and n.value.value is True:
                assert rel.startswith("evaluation/"), f"{rel} releases the joint outputs"
    for p in _every_py("predictions", "serving", "observations") + sorted(ROOT.glob("cli*.py")):
        imp = imports(p)
        assert not [i for i in imp if i.endswith("models.joint") or ".joint." in i or i.endswith("models.team_points") or "points_baselines" in i], (p.name, imp)
        assert not names(p) & {"GaussianFamily", "EmpiricalFamily", "ResidualPool", "GamePredictiveDistribution"}, p.name


SPLITS_MODULES = {"evaluation/splits.py", "evaluation/phase2_splits.py", "evaluation/phase3_splits.py"}
PHASE3_PRIVATE = {"_KEY", "_seal", "_mint", "_POOL_TOKEN", "_entry", "_REPO_ROOT", "_require_package_root", "_gate_config", "_require_committed", "_check_against_head"}
TOKEN_ALTERING = {"__setattr__", "__reduce__", "__reduce_ex__", "__dict__", "deepcopy"}


def _referenced(tree):
    """Every Name id and every Attribute attr in a module, whether called or not."""
    return ({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)})


def test_no_module_outside_the_splits_modules_can_build_alter_or_seal_a_phase3_token():
    """The S4 re-review forged a confirm token with `dataclasses.replace`, `copy` + `object.__setattr__` and direct construction (all as attribute calls the old scan
    did not see). The seal now refuses every altered token at run time; this pins the other half: nothing outside the splits modules even names the seal, the key, the
    mint, or a way to copy or mutate a token, and `replace` is used only on the (non-token) build context."""
    for p in _every_nflpred_py():
        rel = p.relative_to(ROOT).as_posix()
        if rel in SPLITS_MODULES:
            continue
        tree = ast.parse(p.read_text())
        ref = _referenced(tree)
        assert not ref & PHASE3_PRIVATE, (rel, sorted(ref & PHASE3_PRIVATE))
        imports_p3 = any(i.endswith("phase3_splits") for i in imports(p)) or "Phase3Scored" in ref
        if imports_p3:
            assert not ref & TOKEN_ALTERING, (rel, sorted(ref & TOKEN_ALTERING))
            assert not {i.split(".")[0] for i in imports(p)} & {"copy", "pickle", "marshal"}, rel                    # no way to clone a token
            assert not any(isinstance(n, ast.Attribute) and n.attr == "copy" and isinstance(n.value, ast.Name) and n.value.id == "copy" for n in ast.walk(tree)), rel
            for c in ast.walk(tree):
                if isinstance(c, ast.Call) and (getattr(c.func, "attr", None) == "replace" or getattr(c.func, "id", None) == "replace"):
                    first = c.args[0] if c.args else None
                    # str.replace has a string receiver; dataclasses.replace takes the object first. Only the build context may be replaced.
                    if isinstance(c.func, ast.Attribute) and not (isinstance(c.func.value, ast.Name) and c.func.value.id == "dataclasses"):
                        continue
                    assert isinstance(first, ast.Name) and first.id == "ctx", (rel, c.lineno)
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and (getattr(n.func, "id", "") or getattr(n.func, "attr", "")) in ("Phase3Scored", "PoolSeasons"):
                raise AssertionError(f"{rel}:{n.lineno} constructs a Phase 3 token")


def test_the_consumers_of_a_scoring_token_name_the_comparison_themselves():
    """Every call to a consumer that takes a token must pass `comparison=` or run on the tune/pool tokens (None): none may read it back from the token."""
    for rel in ("evaluation/market.py", "evaluation/phase3_suite.py", "evaluation/phase3_report.py"):
        text = (ROOT / rel).read_text()
        assert "getattr(scored, \"comparison\"" not in text and "scored.comparison" not in text and "tok.comparison" not in text.replace("tok.comparison !=", ""), rel
