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
