"""The second quarterback value (experimental, docs/research/PREREG_ROUND6_2026-12-31.md): only the past counts, and the frozen code is left as it was."""
import numpy as np
import pandas as pd
import pytest

from nflpred.features import qb
from nflpred.features import round6 as R6


def _events(n=60, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2005-09-01", periods=n, freq="7D", tz="UTC")
    return pd.DataFrame({"stats_available_at": t, "kickoff_utc": t - pd.Timedelta(hours=12), "qb_id": rng.choice(["a", "b", "c"], n), "opp": rng.choice(["X", "Y"], n), "num": rng.normal(200, 60, n), "den": rng.integers(20, 40, n).astype(float)})


@pytest.mark.parametrize("opponent", [False, True])
def test_only_what_was_known_before_the_cutoff_counts(opponent):
    ev, spec = _events(), R6.QBSpec("scrambles", opponent, 365.0, 150.0)
    cut = pd.Series([ev["stats_available_at"][30]] * 3)
    before = R6.sums(ev, spec, ["a", "b", "nobody"], cut)
    later = ev.copy()
    later.loc[30:, "num"] = 9999.0                                             # the game that becomes known exactly at the cutoff, and all after it
    pd.testing.assert_frame_equal(before, R6.sums(later, spec, ["a", "b", "nobody"], cut))
    assert before["N"][2] == 0 and np.isfinite(before["novice"][2])


def test_without_opponent_and_runs_it_is_the_first_version():
    ev, spec = _events(), R6.QBSpec()
    ids, cut = ["a", "b", "c", "nobody"], pd.Series([ev["stats_available_at"][45]] * 4)

    class Ctx:
        scratch = {"qb_events": ev}
    old = qb.value_lookup(Ctx, ids, cut)["value"].to_numpy()
    new = R6.value(R6.sums(ev, spec, ids, cut), spec, ids, pd.Series(dtype=float), 0.0, 0.0)
    np.testing.assert_allclose(new, old, rtol=1e-12)


def test_the_frozen_value_function_is_put_back_even_after_an_error():
    class Ctx:
        scratch = {"mixture": "kept"}
    frozen = qb.value_lookup
    with pytest.raises(RuntimeError):
        with R6.second_version(Ctx, _events(), R6.QBSpec(), pd.Series(dtype=float), 0.0, 0.0):
            assert qb.value_lookup is not frozen and "mixture" not in Ctx.scratch
            raise RuntimeError
    assert qb.value_lookup is frozen and Ctx.scratch == {"mixture": "kept"}
