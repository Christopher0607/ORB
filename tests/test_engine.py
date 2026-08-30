"""Engine correctness: no lookahead, conservative tie-breaks, cost arithmetic."""
import numpy as np
import pytest

from conftest import make_session
from orb.config import TICK, CostModel
from orb.engine import Signal, simulate_session
from orb.strategies import build


class FixedStrategy:
    """A strategy with a hand-specified signal, for exercising the engine."""

    def __init__(self, sig, decision_minute=574):
        self._sig = sig
        self._decision_minute = decision_minute

    @property
    def decision_minute(self):
        return self._decision_minute

    def generate(self, session):
        return self._sig


def test_no_lookahead_signal_is_unchanged_by_future_data():
    """Corrupting every bar after the decision minute must not move the signal.

    The strategy is handed a session truncated at its decision minute, so this
    is structural rather than a matter of discipline -- but the guarantee is
    worth pinning down, since it is the assumption everything else rests on.
    """
    s = make_session(seed=3)
    strat = build("ema_open", stop_atr=1.0, max_hold_minutes=360)
    from orb.engine import _masked_session

    base = strat.generate(_masked_session(s, strat.decision_minute))
    assert base is not None

    corrupt = make_session(seed=3)
    future1 = corrupt.m1_mins > strat.decision_minute
    future5 = corrupt.m5_mins > strat.decision_minute
    for arr, mask in ((corrupt.m1_close, future1), (corrupt.m1_high, future1),
                      (corrupt.m1_low, future1), (corrupt.m1_open, future1),
                      (corrupt.m5_close, future5), (corrupt.m5_high, future5),
                      (corrupt.m5_low, future5), (corrupt.m5_ema12, future5)):
        arr[mask] = np.nan
    for v in corrupt.m5_emas.values():
        v[future5] = np.nan

    after = strat.generate(_masked_session(corrupt, strat.decision_minute))
    assert after is not None
    assert after.direction == base.direction
    assert after.entry_price == base.entry_price
    assert after.stop_price == base.stop_price


def test_stop_wins_when_stop_and_target_share_a_bar():
    """With only OHLC we cannot order two touches inside one minute, so the
    engine must assume the stop filled first."""
    s = make_session(n_1m=60, seed=1)
    entry = float(s.m1_close[0])
    # Put both levels inside the range of the very next bar.
    s.m1_high[1] = entry + 50
    s.m1_low[1] = entry - 50
    sig = Signal(direction=1, entry_minute=int(s.m1_mins[0]), entry_price=entry,
                 stop_price=entry - 10, target_price=entry + 10, risk_points=10)
    r = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[0])), CostModel(), 1)
    assert r.trade.exit_reason == "stop"
    assert r.trade.exit_price == pytest.approx(entry - 10)


def test_cost_arithmetic_matches_by_hand():
    """A 10-point winner on 2 MNQ, 1 tick slippage per side, $1.20 per RT."""
    s = make_session(n_1m=60, seed=2)
    entry = float(s.m1_close[0])
    s.m1_high[1:] = entry + 100          # target reached immediately
    s.m1_low[1:] = entry - 0.25
    sig = Signal(direction=1, entry_minute=int(s.m1_mins[0]), entry_price=entry,
                 stop_price=entry - 100, target_price=entry + 10, risk_points=10)
    costs = CostModel(point_value=2.0, commission_per_rt=1.20, slippage_ticks=1.0)
    r = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[0])), costs, 2)
    t = r.trade
    assert t.gross_points == pytest.approx(10.0)
    assert t.gross_dollars == pytest.approx(10.0 * 2.0 * 2)         # $40
    # slippage: 2 sides x 1 tick x 0.25 = 0.5 pt -> $1/contract, plus $1.20 comm
    assert t.cost_dollars == pytest.approx(2 * (0.5 * 2.0 + 1.20))  # $4.40
    assert t.net_dollars == pytest.approx(40.0 - 4.40)


def test_costs_scale_linearly_with_contracts():
    """The prop simulator rescales a one-contract backtest to any size, which
    is only valid if every dollar figure is linear in contract count."""
    s = make_session(n_1m=120, seed=5)
    entry = float(s.m1_close[0])
    sig = Signal(direction=1, entry_minute=int(s.m1_mins[0]), entry_price=entry,
                 stop_price=entry - 20, risk_points=20)
    costs = CostModel()
    one = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[0])), costs, 1)
    five = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[0])), costs, 5)
    assert five.trade.net_dollars == pytest.approx(5 * one.trade.net_dollars)
    assert five.equity_low.min() == pytest.approx(5 * one.equity_low.min())


def test_exit_scan_starts_after_the_entry_bar():
    """We are filled on the close of the decision bar, so that bar's own range
    is already behind us; the next bar is the first that can stop us out."""
    s = make_session(n_1m=60, seed=4)
    k = 0
    entry = float(s.m1_close[k])
    s.m1_low[k] = entry - 999           # would trigger if the entry bar counted
    s.m1_low[k + 1] = entry - 0.25
    sig = Signal(direction=1, entry_minute=int(s.m1_mins[k]), entry_price=entry,
                 stop_price=entry - 5, risk_points=5)
    r = simulate_session(s, FixedStrategy(sig, int(s.m1_mins[k])), CostModel(), 1)
    assert r.trade.exit_minute > s.m1_mins[k]


def test_equity_path_is_flat_before_entry():
    s = make_session(n_1m=120, seed=6)
    strat = build("ema_open", stop_atr=1.0, max_hold_minutes=60)
    r = simulate_session(s, strat, CostModel(), 1)
    if r.trade is None:
        pytest.skip("no signal on this synthetic session")
    before = r.minutes < r.trade.entry_minute
    assert np.allclose(r.equity_close[before], 0.0)
    assert np.allclose(r.equity_low[before], 0.0)
