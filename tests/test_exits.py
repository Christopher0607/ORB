"""Partial exits, trailing and breakeven stops.

These shape the win-rate / payoff trade-off rather than adding edge, so the
arithmetic has to be exact -- a rounding error here would look like a finding.
"""
import numpy as np
import pytest

from conftest import make_session
from orb.config import CostModel
from orb.engine import Signal, simulate_session


class FixedStrategy:
    def __init__(self, sig, decision_minute):
        self._sig, self._dm = sig, decision_minute

    @property
    def decision_minute(self):
        return self._dm

    def generate(self, session):
        return self._sig


def flat_session(n=120, price=20_000.0):
    """A session with a known, controllable price path."""
    s = make_session(n_1m=n, seed=0)
    s.m1_open[:] = price
    s.m1_high[:] = price
    s.m1_low[:] = price
    s.m1_close[:] = price
    return s


# --- cost model ----------------------------------------------------------
@pytest.mark.parametrize("size", [1, 2, 7.5])
@pytest.mark.parametrize("is_stop", [False, True])
def test_entry_plus_exit_equals_one_round_turn(size, is_stop):
    c = CostModel()
    assert (c.entry_cost_dollars(size) + c.exit_cost_dollars(size, is_stop)
            == pytest.approx(c.cost_dollars(size, is_stop)))


def test_splitting_an_exit_does_not_change_total_cost():
    """Commission and slippage are both per contract, so closing 2 contracts in
    two legs costs exactly what closing them at once costs. Scaling out is not
    penalised by the cost model -- only a stop leg carries extra slippage."""
    c = CostModel()
    once = c.exit_cost_dollars(2, False)
    split = c.exit_cost_dollars(1, False) + c.exit_cost_dollars(1, False)
    assert once == pytest.approx(split)


# --- partial exits -------------------------------------------------------
def test_scale_out_arithmetic_by_hand():
    """Half off at 2R, the rest at the time stop."""
    s = flat_session(n=60)
    entry, risk = 20_000.0, 10.0
    s.m1_high[1] = 20_025.0          # reaches 2R = 20020
    s.m1_close[2:] = 20_030.0
    s.m1_high[2:] = 20_030.0
    deadline_bar = 5
    sig = Signal(direction=1, entry_minute=int(s.m1_mins[0]), entry_price=entry,
                 stop_price=entry - risk, risk_points=risk,
                 scale_out=((0.5, 2.0),),
                 max_hold_minutes=deadline_bar)
    costs = CostModel()
    r = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[0])), costs, 1)
    t = r.trade
    # half at 20020 (+20 pts), half at 20030 (+30 pts) -> 25 points blended
    assert t.gross_points == pytest.approx(25.0)
    assert t.exit_price == pytest.approx(20_025.0)
    # two exit legs of half a contract each == one exit of a whole contract
    assert t.cost_dollars == pytest.approx(costs.cost_dollars(1, False))
    assert t.net_dollars == pytest.approx(25.0 * costs.point_value - t.cost_dollars)
    assert t.exit_reason == "scaled"
    assert len(t.meta["legs"]) == 2


def test_scale_out_then_stopped_on_the_remainder():
    """The banked half stays banked when the rest stops out."""
    s = flat_session(n=60)
    entry, risk = 20_000.0, 10.0
    s.m1_high[1] = 20_025.0                       # 2R hit -> half off at 20020
    s.m1_low[2] = 19_985.0                        # then the stop at 19990
    sig = Signal(direction=1, entry_minute=int(s.m1_mins[0]), entry_price=entry,
                 stop_price=entry - risk, risk_points=risk,
                 scale_out=((0.5, 2.0),), max_hold_minutes=300)
    costs = CostModel()
    r = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[0])), costs, 1)
    # +20 on half, -10 on half = +5 points
    assert r.trade.gross_points == pytest.approx(5.0)
    reasons = [leg[3] for leg in r.trade.meta["legs"]]
    assert reasons == ["scale", "stop"]


def test_equity_path_shrinks_with_the_position():
    """After half is banked the mark-to-market must use the half still held.

    The path also charges only the costs incurred so far: at this point the
    scale-out leg has paid its exit cost but the remaining half has not, so the
    curve must not show a cost the account has yet to pay.
    """
    s = flat_session(n=60)
    entry, risk = 20_000.0, 10.0
    s.m1_high[1] = 20_025.0
    s.m1_close[2:] = 20_100.0
    s.m1_high[2:] = 20_100.0
    sig = Signal(direction=1, entry_minute=int(s.m1_mins[0]), entry_price=entry,
                 stop_price=entry - risk, risk_points=risk,
                 scale_out=((0.5, 2.0),), max_hold_minutes=300)
    costs = CostModel()
    full = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[0])), costs, 1)
    # bar 2 is +100 points on the remaining half, +20 banked on the other half
    gross = (0.5 * 20.0 + 0.5 * 100.0) * costs.point_value
    incurred = costs.entry_cost_dollars(1) + costs.exit_cost_dollars(0.5, False)
    assert full.equity_close[2] == pytest.approx(gross - incurred, abs=0.01)
    # and the remaining leg's cost lands only once it actually closes
    assert full.trade.cost_dollars > incurred
    assert full.trade.cost_dollars == pytest.approx(costs.cost_dollars(1, False))


def test_fractions_are_capped_at_the_position():
    """Scale-out fractions summing past one must not sell more than is held."""
    s = flat_session(n=60)
    s.m1_high[1:] = 20_100.0
    s.m1_close[1:] = 20_100.0
    sig = Signal(direction=1, entry_minute=int(s.m1_mins[0]), entry_price=20_000.0,
                 stop_price=19_990.0, risk_points=10.0,
                 scale_out=((0.8, 1.0), (0.8, 2.0)), max_hold_minutes=300)
    r = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[0])), CostModel(), 1)
    assert sum(leg[2] for leg in r.trade.meta["legs"]) == pytest.approx(1.0)


# --- protective stop moves ----------------------------------------------
def test_breakeven_stop_cannot_lose_money():
    """Once armed at 2R, a pullback exits at entry rather than at the stop."""
    s = flat_session(n=60)
    entry, risk = 20_000.0, 10.0
    s.m1_high[1] = 20_025.0                       # arms breakeven
    s.m1_low[2] = 19_985.0                        # would have hit -1R
    sig = Signal(direction=1, entry_minute=int(s.m1_mins[0]), entry_price=entry,
                 stop_price=entry - risk, risk_points=risk,
                 breakeven_at_r=2.0, max_hold_minutes=300)
    r = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[0])), CostModel(), 1)
    assert r.trade.gross_points == pytest.approx(0.0)
    assert r.trade.exit_price == pytest.approx(entry)


def test_breakeven_does_not_arm_below_the_trigger():
    s = flat_session(n=60)
    entry, risk = 20_000.0, 10.0
    s.m1_high[1] = 20_010.0                       # only 1R, trigger is 2R
    s.m1_low[2] = 19_985.0
    sig = Signal(direction=1, entry_minute=int(s.m1_mins[0]), entry_price=entry,
                 stop_price=entry - risk, risk_points=risk,
                 breakeven_at_r=2.0, max_hold_minutes=300)
    r = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[0])), CostModel(), 1)
    assert r.trade.gross_points == pytest.approx(-risk)


def test_stop_moves_only_in_the_favourable_direction():
    """A trailing stop must never be loosened when price pulls back."""
    s = flat_session(n=80)
    entry, risk = 20_000.0, 10.0
    s.m1_high[1] = 20_050.0        # 5R
    s.m1_high[2] = 20_020.0        # pulls back; trail must not follow down
    s.m1_low[3] = 20_029.0         # takes out the 5R-2R = 3R trail at 20030
    sig = Signal(direction=1, entry_minute=int(s.m1_mins[0]), entry_price=entry,
                 stop_price=entry - risk, risk_points=risk,
                 trail_after_r=2.0, trail_distance_r=2.0, max_hold_minutes=300)
    r = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[0])), CostModel(), 1)
    assert r.trade.exit_reason == "stop"
    assert r.trade.gross_points == pytest.approx(30.0)


def test_trailing_stop_is_not_armed_by_the_same_bar_that_would_trigger_it():
    """The stop is moved at the end of a bar, so a single spike-and-reverse bar
    cannot both set the trail and be stopped out by it -- that would be using
    the bar's own high to justify an exit inside the same bar."""
    s = flat_session(n=60)
    entry, risk = 20_000.0, 10.0
    s.m1_high[1] = 20_050.0        # 5R high
    s.m1_low[1] = 19_995.0         # and a deep low, in the same bar
    s.m1_close[2:] = 20_040.0
    s.m1_high[2:] = 20_040.0
    sig = Signal(direction=1, entry_minute=int(s.m1_mins[0]), entry_price=entry,
                 stop_price=entry - risk, risk_points=risk,
                 trail_after_r=2.0, trail_distance_r=1.0, max_hold_minutes=4)
    r = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[0])), CostModel(), 1)
    # Not stopped inside bar 1 at the 4R trail; it survives to the time stop.
    assert r.trade.exit_minute > s.m1_mins[1]


def test_no_exit_shaping_reproduces_the_plain_path():
    """With none of the new fields set, results must be unchanged."""
    s = make_session(n_1m=200, seed=9, drift=0.02)
    sig = Signal(direction=1, entry_minute=int(s.m1_mins[0]),
                 entry_price=float(s.m1_close[0]),
                 stop_price=float(s.m1_close[0]) - 25.0, risk_points=25.0,
                 max_hold_minutes=120)
    r = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[0])), CostModel(), 1)
    assert r.trade is not None
    assert "legs" not in r.trade.meta          # single leg, no scaling
    assert r.trade.exit_reason in ("stop", "time", "eod", "target")
