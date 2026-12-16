"""Argument validation for power.py: nonsense inputs are refused with ValueError, never a ZeroDivisionError or a silent wrong number."""
import pytest

from nflpred.evaluation import power as P


@pytest.mark.parametrize("call", [
    lambda: P.n_for_power(0.0), lambda: P.n_for_power(-0.003, sd=0), lambda: P.n_for_power(-0.003, alpha=0), lambda: P.n_for_power(-0.003, alpha=1),
    lambda: P.n_for_power(-0.003, target=1), lambda: P.n_for_power(-0.003, target=0), lambda: P.power(100, -0.003, sd=0), lambda: P.power(100, -0.003, sd=-1),
    lambda: P.power(100, -0.003, alpha=0), lambda: P.power(100, -0.003, alpha=1), lambda: P.implied_sd(0.01, -0.01, 100), lambda: P.implied_sd(0.01, 0.01, 100),
    lambda: P.implied_sd(-0.01, 0.01, 0), lambda: P.implied_sd(-0.01, 0.01, 100, level=1.0), lambda: P.accrual(78, 1.5), lambda: P.accrual(78, -1.0),
    lambda: P.crossing(100, 78, 1.5)])
def test_invalid_arguments_raise_value_error(call):
    with pytest.raises(ValueError):
        call()


def test_boundary_values_still_work():
    assert P.accrual(78, 0.0)[0]["cumulative"] == 0.0 and P.accrual(78, 1.0)[0]["cumulative"] == 78.0
    assert P.power(0, -0.003) == 0.0
