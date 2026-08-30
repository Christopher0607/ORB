"""Strategy-level invariants that hold regardless of parameters."""
import numpy as np
import pytest

from conftest import make_session
from orb.config import RTH_OPEN_MIN
from orb.engine import _masked_session
from orb.strategies import REGISTRY, build


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_strategy_respects_its_decision_minute(name):
    """No strategy may look at a bar later than the minute it declares."""
    s = make_session(seed=11)
    strat = build(name)
    view = _masked_session(s, strat.decision_minute)
    assert view.m1_mins.max(initial=0) <= strat.decision_minute
    assert view.m5_mins.max(initial=0) <= strat.decision_minute


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_signals_are_internally_consistent(name):
    s = make_session(seed=12, drift=0.05)
    strat = build(name)
    sig = strat.generate(_masked_session(s, strat.decision_minute))
    if sig is None:
        pytest.skip("no signal for this synthetic session")
    assert sig.direction in (1, -1)
    assert sig.entry_minute >= RTH_OPEN_MIN
    if sig.stop_price is not None:
        # The stop must sit on the losing side of the entry.
        assert (sig.stop_price < sig.entry_price if sig.direction == 1
                else sig.stop_price > sig.entry_price)
    if sig.risk_points is not None:
        assert sig.risk_points > 0


def test_ema_open_direction_follows_the_ema_relationship():
    above = make_session(seed=1, ema_offset=-50.0)     # close well above the EMA
    below = make_session(seed=1, ema_offset=+50.0)     # close well below it
    strat = build("ema_open")
    assert strat.generate(_masked_session(above, strat.decision_minute)).direction == 1
    assert strat.generate(_masked_session(below, strat.decision_minute)).direction == -1


def test_long_only_mode_suppresses_shorts():
    below = make_session(seed=1, ema_offset=+50.0)
    strat = build("ema_open", direction_mode="long")
    assert strat.generate(_masked_session(below, strat.decision_minute)) is None


def test_signal_bar_choice_moves_the_decision_minute():
    for bar in (5, 15, 30):
        strat = build("ema_open", signal_bar_minutes=bar)
        assert strat.decision_minute == RTH_OPEN_MIN + bar - 1


def test_volatility_filter_can_stand_the_strategy_down():
    s = make_session(seed=1, ema_offset=-50.0)
    s.ctx["atr_ratio"] = 0.4
    permissive = build("ema_open")
    strict = build("ema_open", atr_ratio_min=1.0)
    assert permissive.generate(_masked_session(s, permissive.decision_minute)) is not None
    assert strict.generate(_masked_session(s, strict.decision_minute)) is None


def test_stop_distance_scales_with_the_atr_multiple():
    s = make_session(seed=1, ema_offset=-50.0, atr=10.0)
    a = build("ema_open", stop_atr=1.0).generate(_masked_session(s, 574))
    b = build("ema_open", stop_atr=2.0).generate(_masked_session(s, 574))
    assert (a.entry_price - a.stop_price) == pytest.approx(10.0)
    assert (b.entry_price - b.stop_price) == pytest.approx(20.0)
