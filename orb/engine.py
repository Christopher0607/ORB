"""Minute-level, path-dependent backtest engine.

Two design decisions drive everything here.

**Signals on 5-minute bars, fills on 1-minute bars.** The 5-minute series
carries EMA12/ATR14 and is what the strategies reason about. Resolving exits on
that same series would hide the intrabar path: a configuration whose stop is
roughly one 5-minute ATR wide gets hit inside the bar far more often than the
5-minute OHLC suggests. Exits are therefore walked bar by bar on the 1-minute
series.

**No lookahead by construction.** A strategy never receives the full session.
It declares the minute at which it decides, and :func:`_masked_session` hands
it a session truncated at that minute. Future bars are not merely off-limits,
they are absent.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import RTH_CLOSE_MIN, CostModel
from .data import Session


@dataclass
class Signal:
    """A strategy's decision for one session."""

    direction: int                    # +1 long, -1 short
    entry_minute: int                 # ET minutes past midnight
    entry_price: float
    stop_price: float | None = None
    target_price: float | None = None
    max_hold_minutes: int | None = None
    risk_points: float | None = None  # denominator for R-multiples
    # Optional exit shaping. Each moves the trade along the win-rate / payoff
    # curve rather than adding edge: taking profit earlier converts some of the
    # right tail into more frequent, smaller wins.
    scale_out: tuple = ()             # ((fraction, r_multiple), ...)
    breakeven_at_r: float | None = None
    trail_after_r: float | None = None
    trail_distance_r: float | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class ExitLeg:
    """One piece of a position being closed."""

    minute: int
    price: float
    fraction: float          # of the original position
    reason: str


@dataclass
class Trade:
    date: object
    year: int
    direction: int
    entry_minute: int
    entry_price: float
    exit_minute: int
    exit_price: float
    exit_reason: str                  # stop | target | time | eod
    contracts: int
    gross_points: float
    gross_dollars: float
    cost_dollars: float
    net_dollars: float
    risk_points: float
    r_multiple: float
    mae_points: float                 # worst adverse excursion while open
    mfe_points: float                 # best favourable excursion while open
    bars_held: int
    meta: dict = field(default_factory=dict)


@dataclass
class SessionResult:
    """Per-session output, including the intraday equity path the prop-firm
    rule engine needs to evaluate a trailing drawdown."""

    date: object
    year: int
    trade: Trade | None
    minutes: np.ndarray               # ET minute of each 1m bar
    equity_close: np.ndarray          # running $ P&L marked at each bar close
    equity_low: np.ndarray            # running $ P&L at the worst point of each bar

    @property
    def net_dollars(self) -> float:
        return self.trade.net_dollars if self.trade else 0.0

    @property
    def worst_intraday(self) -> float:
        return float(self.equity_low.min()) if len(self.equity_low) else 0.0

    @property
    def best_intraday(self) -> float:
        return float(self.equity_close.max()) if len(self.equity_close) else 0.0


def _masked_session(s: Session, upto_minute: int) -> Session:
    """A copy of ``s`` containing only bars at or before ``upto_minute``.

    This is what makes lookahead structurally impossible rather than merely
    discouraged.
    """
    m1 = s.m1_mins <= upto_minute
    m5 = s.m5_mins <= upto_minute
    return Session(
        date=s.date, year=s.year,
        m1_mins=s.m1_mins[m1], m1_open=s.m1_open[m1], m1_high=s.m1_high[m1],
        m1_low=s.m1_low[m1], m1_close=s.m1_close[m1], m1_volume=s.m1_volume[m1],
        m5_mins=s.m5_mins[m5], m5_open=s.m5_open[m5], m5_high=s.m5_high[m5],
        m5_low=s.m5_low[m5], m5_close=s.m5_close[m5],
        m5_ema12=s.m5_ema12[m5], m5_atr14=s.m5_atr14[m5],
        m5_emas={p: v[m5] for p, v in s.m5_emas.items()},
        prev_close=s.prev_close, prev_high=s.prev_high, prev_low=s.prev_low,
        ctx=s.ctx,
    )


def simulate_session(session: Session, strategy, costs: CostModel,
                     contracts: int = 1) -> SessionResult:
    """Run one strategy over one session and return the trade and equity path.

    A position may be closed in pieces. Ordering within a bar is deliberate and
    always conservative: the protective stop is tested first, then scale-out
    levels, then the final target, then the time stop. Protective-stop moves
    (breakeven, trailing) are applied only at the *end* of a bar, so a stop can
    never be tightened using the same bar's extreme that would then trigger it.
    """
    n = session.n_bars
    eq_close = np.zeros(n)
    eq_low = np.zeros(n)
    empty = SessionResult(session.date, session.year, None,
                          session.m1_mins, eq_close, eq_low)
    if n == 0:
        return empty

    view = _masked_session(session, strategy.decision_minute)
    sig = strategy.generate(view)
    if sig is None or sig.direction == 0:
        return empty

    start = session.m1_index_at_or_after(sig.entry_minute)
    if start is None or start >= n - 1:
        return empty

    d = sig.direction
    ent = sig.entry_price
    pv = costs.point_value
    hi, lo, cl, mins = session.m1_high, session.m1_low, session.m1_close, session.m1_mins

    deadline = (sig.entry_minute + sig.max_hold_minutes
                if sig.max_hold_minutes is not None else RTH_CLOSE_MIN)

    risk = sig.risk_points if sig.risk_points else (
        abs(ent - sig.stop_price) if sig.stop_price is not None else float("nan"))
    r_ok = bool(np.isfinite(risk)) and risk > 0

    stop = sig.stop_price
    remaining = 1.0
    realized_pts = 0.0            # fraction-weighted points already banked
    legs: list[ExitLeg] = []
    pending = sorted(sig.scale_out, key=lambda x: x[1]) if sig.scale_out else []
    be_armed = False
    peak_r = 0.0
    mae = mfe = 0.0
    exit_i = None
    cost = costs.entry_cost_dollars(contracts)

    # Per-bar snapshots, so the equity path can follow a shrinking position.
    rem_before = np.zeros(n)
    rem_after = np.zeros(n)
    real_after = np.zeros(n)
    cost_after = np.zeros(n)

    for i in range(start + 1, n):
        rem_before[i] = remaining
        adverse = (lo[i] - ent) if d > 0 else (ent - hi[i])
        favour = (hi[i] - ent) if d > 0 else (ent - lo[i])
        mae = min(mae, adverse)
        mfe = max(mfe, favour)

        # 1. protective stop, first and always
        if stop is not None and (lo[i] <= stop if d > 0 else hi[i] >= stop):
            legs.append(ExitLeg(int(mins[i]), float(stop), remaining, "stop"))
            realized_pts += (stop - ent) * d * remaining
            cost += costs.exit_cost_dollars(contracts * remaining, True)
            remaining = 0.0
            exit_i = i

        # 2. scale-out levels, nearest first
        if exit_i is None:
            while pending and r_ok and remaining > 1e-9:
                frac, rmult = pending[0]
                px = ent + d * rmult * risk
                if not (hi[i] >= px if d > 0 else lo[i] <= px):
                    break
                take = min(float(frac), remaining)
                legs.append(ExitLeg(int(mins[i]), float(px), take, "scale"))
                realized_pts += (px - ent) * d * take
                cost += costs.exit_cost_dollars(contracts * take, False)
                remaining -= take
                pending.pop(0)
            if remaining <= 1e-9:
                exit_i = i

        # 3. final target
        if exit_i is None and sig.target_price is not None and (
                hi[i] >= sig.target_price if d > 0 else lo[i] <= sig.target_price):
            legs.append(ExitLeg(int(mins[i]), float(sig.target_price), remaining, "target"))
            realized_pts += (sig.target_price - ent) * d * remaining
            cost += costs.exit_cost_dollars(contracts * remaining, False)
            remaining = 0.0
            exit_i = i

        # 4. time stop
        if exit_i is None and mins[i] >= deadline:
            legs.append(ExitLeg(int(mins[i]), float(cl[i]), remaining, "time"))
            realized_pts += (cl[i] - ent) * d * remaining
            cost += costs.exit_cost_dollars(contracts * remaining, False)
            remaining = 0.0
            exit_i = i

        rem_after[i] = remaining
        real_after[i] = realized_pts
        cost_after[i] = cost
        if exit_i is not None:
            break

        # 5. move the protective stop for the NEXT bar only
        if r_ok:
            peak_r = max(peak_r, favour / risk)
            if sig.breakeven_at_r is not None and not be_armed and peak_r >= sig.breakeven_at_r:
                stop = ent if stop is None else (max(stop, ent) if d > 0 else min(stop, ent))
                be_armed = True
            if (sig.trail_after_r is not None and sig.trail_distance_r is not None
                    and peak_r >= sig.trail_after_r):
                cand = ent + d * (peak_r - sig.trail_distance_r) * risk
                stop = cand if stop is None else (max(stop, cand) if d > 0 else min(stop, cand))

    if exit_i is None:
        exit_i = n - 1
        legs.append(ExitLeg(int(mins[exit_i]), float(cl[exit_i]), remaining, "eod"))
        realized_pts += (cl[exit_i] - ent) * d * remaining
        cost += costs.exit_cost_dollars(contracts * remaining, False)
        remaining = 0.0
        rem_after[exit_i] = 0.0
        real_after[exit_i] = realized_pts
        cost_after[exit_i] = cost

    # Blended exit: the leg fractions sum to one, so this is the size-weighted
    # average fill and (exit_px - ent) * d reproduces the realised points.
    exit_px = sum(leg.price * leg.fraction for leg in legs)
    reason = legs[-1].reason if len(legs) == 1 else (
        "scaled" if any(l.reason == "scale" for l in legs) else legs[-1].reason)
    gross_pts = realized_pts
    gross_usd = gross_pts * pv * contracts
    net = gross_usd - cost

    trade = Trade(
        date=session.date, year=session.year, direction=d,
        entry_minute=int(mins[start]), entry_price=float(ent),
        exit_minute=int(legs[-1].minute), exit_price=float(exit_px),
        exit_reason=reason, contracts=contracts,
        gross_points=float(gross_pts), gross_dollars=float(gross_usd),
        cost_dollars=float(cost), net_dollars=float(net),
        risk_points=float(risk) if r_ok else float("nan"),
        r_multiple=float(gross_pts / risk) if r_ok else float("nan"),
        mae_points=float(mae), mfe_points=float(mfe),
        bars_held=int(exit_i - start), meta=dict(sig.meta),
    )
    if len(legs) > 1:
        trade.meta["legs"] = [(l.minute, l.price, l.fraction, l.reason) for l in legs]

    # Equity path. While the position is open it is marked to market at the
    # size actually held; the low mark uses the size at the START of the bar,
    # since a scale-out inside the bar may happen after the adverse excursion.
    for i in range(start + 1, exit_i + 1):
        banked = real_after[i] * pv * contracts
        held_close = rem_after[i] * (cl[i] - ent) * d * pv * contracts
        eq_close[i] = banked + held_close - cost_after[i]
        adverse_i = (lo[i] - ent) if d > 0 else (ent - hi[i])
        held_low = rem_before[i] * adverse_i * pv * contracts
        eq_low[i] = min(eq_close[i], real_after[i] * pv * contracts + held_low - cost_after[i])
    idx = np.arange(n)
    eq_close[idx > exit_i] = net
    eq_low[idx > exit_i] = net
    eq_close[exit_i] = net
    eq_low[exit_i] = min(net, eq_low[exit_i])

    return SessionResult(session.date, session.year, trade, mins, eq_close, eq_low)


def run_backtest(sessions: list[Session], strategy, costs: CostModel,
                 contracts: int = 1) -> list[SessionResult]:
    return [simulate_session(s, strategy, costs, contracts) for s in sessions]


def trades_frame(results: list[SessionResult]):
    """Flatten session results into a tidy trade table."""
    import pandas as pd

    rows = []
    for r in results:
        if r.trade is None:
            continue
        t = r.trade
        rows.append(dict(
            date=t.date, year=t.year, direction=t.direction,
            entry_minute=t.entry_minute, entry_price=t.entry_price,
            exit_minute=t.exit_minute, exit_price=t.exit_price,
            exit_reason=t.exit_reason, contracts=t.contracts,
            gross_points=t.gross_points, gross_dollars=t.gross_dollars,
            cost_dollars=t.cost_dollars, net_dollars=t.net_dollars,
            risk_points=t.risk_points, r_multiple=t.r_multiple,
            mae_points=t.mae_points, mfe_points=t.mfe_points,
            bars_held=t.bars_held, **t.meta,
        ))
    return pd.DataFrame(rows)
