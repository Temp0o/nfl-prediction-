"""The committed tune report is exactly what the code renders from the committed tune results (no scoring, nothing read but the two committed files).

If this fails after a change to the report code, re-render with `nflpred phase3 render-report` and commit both; if it fails without one, the saved numbers or the
report were edited by hand."""
import json
from pathlib import Path

import pytest

from nflpred.evaluation import phase3_report as R

S5 = Path(__file__).resolve().parents[1] / "experiments" / "phase3" / "s5"


@pytest.mark.skipif(not (S5 / "tune_results.json").exists(), reason="no committed S5 run")
def test_the_committed_tune_report_is_the_rendering_of_the_committed_results():
    saved = json.loads((S5 / "tune_results.json").read_text())
    meta = {**saved["meta"], "caveats": R.CAVEATS}
    md = R.render_tune_report(saved["results"], saved["market"], meta)
    assert md == (S5 / "tune_report.md").read_text()
    assert saved["meta"]["results_run_id"] in md and saved["meta"]["rendered_by_commit"][:12] in md


@pytest.mark.skipif(not (S5 / "j3_pass_rate.json").exists(), reason="no committed J3 pass-rate model output")
def test_the_j3_pass_rate_model_output_is_committed_with_its_inputs():
    j = json.loads((S5 / "j3_pass_rate.json").read_text())
    pr = j["pass_rate"]
    assert set(pr) == {"0.000", "0.045", "0.100"} and pr["0.000"] < pr["0.045"] < pr["0.100"]
    assert j["likelihood_ratio_of_a_pass_rho_0.045_vs_0"] == pytest.approx(pr["0.045"] / pr["0.000"])
