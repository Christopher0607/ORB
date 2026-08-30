"""Metrics, null models and the fee arithmetic."""
import numpy as np
import pandas as pd
import pytest

from orb.config import NO_ACTIVATION_FEE, STANDARD
from orb.metaev import breakeven_months
from orb.metrics import concentration, max_drawdown, summarise_trades
from orb.montecarlo import demean_days
from orb.propfirm import DaySummary


def test_max_drawdown_on_a_known_path():
    net = pd.Series([100, -50, -80, 200])        # equity 100, 50, -30, 170
    assert max_drawdown(net) == pytest.approx(-130.0)


def test_summarise_reports_profit_factor_and_mar():
    net = pd.Series([100.0, -50.0, 100.0, -50.0])
    tf = pd.DataFrame({"net_dollars": net, "r_multiple": [1, -1, 1, -1]})
    s = summarise_trades(tf)
    assert s["profit_factor"] == pytest.approx(2.0)
    assert s["total"] == pytest.approx(100.0)
    assert s["max_dd"] == pytest.approx(-50.0)
    assert s["mar"] == pytest.approx(2.0)


def test_concentration_flags_a_single_dominant_day():
    tf = pd.DataFrame({"net_dollars": [1000.0] + [10.0] * 20})
    c = concentration(tf)
    assert c["best_day_share"] > 0.8
    assert c["days_to_half_profit"] == 1


def test_demeaning_removes_drift_but_keeps_spread():
    """The zero-edge control must neutralise expectancy without flattening the
    distribution -- otherwise it would not be a fair comparison."""
    rng = np.random.default_rng(0)
    vals = rng.normal(5.0, 50.0, 500)
    days = [DaySummary("d", v, min(v, 0.0) - 10, max(v, 0.0), 25.0) for v in vals]
    null = demean_days(days)
    assert abs(np.mean([d.final for d in null])) < 1e-9
    assert np.std([d.final for d in null]) == pytest.approx(
        np.std([d.final for d in days]))
    assert [d.max_dd for d in null] == [d.max_dd for d in days]


def test_plan_breakeven_matches_the_closed_form():
    """49(M+R) + 149  <  85(M+R)   ->   M+R > 149/36 = 4.14"""
    assert breakeven_months(STANDARD, NO_ACTIVATION_FEE) == pytest.approx(149 / 36, rel=1e-9)


@pytest.mark.parametrize("months,resets", [(1, 0), (3, 1), (6, 2), (10, 5)])
def test_cheaper_plan_flips_at_the_breakeven_point(months, resets):
    s = STANDARD.total_cost(months, resets)
    n = NO_ACTIVATION_FEE.total_cost(months, resets)
    if months + resets > breakeven_months(STANDARD, NO_ACTIVATION_FEE):
        assert s < n
    else:
        assert s >= n
