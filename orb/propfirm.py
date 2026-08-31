"""Topstep 50K Combine rule engine.

The account is path-dependent: a trailing maximum-loss limit can end a run on
an intraday excursion that the daily P&L never shows. Evaluating that honestly
means looking at the minute-level equity path, not the daily total.

Doing so naively would make a 10,000-run Monte Carlo far too slow, so each
session is reduced up front to three scalars that are *sufficient* for the
rules. The derivation, for a day whose equity path (starting at zero) is
``p(t)``, an incoming account balance ``B`` and an incoming equity peak ``P0``:

    equity            E(t) = B + p(t)
    running peak      P(t) = max(P0, B + M(t))    where M(t) = running max of p
    breach            E(t) < P(t) - L             where L is the loss limit

Because ``max(a, b) >= a`` and ``>= b``, that breach condition holds for some
``t`` exactly when either

    min_t p_low(t)  <  P0 - B - L          -- the incoming peak binds, or
    max_t (M(t) - p_low(t))  >  L          -- a within-day peak binds.

Both quantities are properties of the day alone. Since every dollar figure
scales linearly with contract count (costs included), one backtest at one
contract can be rescaled to any size. Hence :class:`DaySummary`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import PropFirmRules


@dataclass(frozen=True)
class DaySummary:
    """Everything the rule engine needs about one session, at 1 contract."""

    date: object
    final: float        # realised P&L for the day
    low: float          # worst point of the intraday equity path
    high: float         # best point of the intraday equity path
    max_dd: float       # largest drawdown from a running within-day peak

    @staticmethod
    def from_result(result) -> "DaySummary":
        lo, cl = result.equity_low, result.equity_close
        if len(cl) == 0:
            return DaySummary(result.date, 0.0, 0.0, 0.0, 0.0)
        running_peak = np.maximum.accumulate(cl)
        return DaySummary(
            date=result.date,
            final=float(result.net_dollars),
            low=float(lo.min()),
            high=float(cl.max()),
            max_dd=float((running_peak - lo).max()),
        )


def summarise(results) -> list[DaySummary]:
    return [DaySummary.from_result(r) for r in results]


@dataclass
class CombineOutcome:
    passed: bool
    failed: bool
    fail_reason: str | None      # "mll" | "dll" | None
    days_used: int
    profit: float
    peak_profit: float
    best_day: float
    winning_days: int
    consistency_ratio: float     # best_day / total_profit
    blocked_by_consistency: bool  # hit the target but the 50% rule held it back
    dll_hits: int = 0            # days the daily limit was touched (lockout or fatal)


def simulate_combine(days: list[DaySummary], rules: PropFirmRules, contracts: int,
                     start: int = 0, max_days: int = 250,
                     dll_action: str = "lockout") -> CombineOutcome:
    """Run one Combine attempt over ``days[start:]``.

    ``dll_action`` controls what breaching the daily loss limit does:

    ``lockout``
        The platform stops you trading for the rest of that day, the loss is
        capped at the limit, and the attempt continues. This is the reading
        implied by Topstep marketing the limit as a "Responsible Trading
        Advantage" -- a protective feature rather than a way to fail.
    ``fail``
        The breach ends the attempt. The stricter reading.

    Both are reported, because the screenshots do not settle it.
    """
    n = len(days)
    if start >= n:
        return CombineOutcome(False, True, "no_data", 0, 0.0, 0.0, 0.0, 0, 0.0, False, 0)

    balance = 0.0            # profit relative to the starting balance
    peak = 0.0               # high-water mark of equity, same units
    mll_floor = -rules.max_loss_limit   # absolute equity floor, trails upward
    best_day = 0.0
    winning_days = 0
    peak_profit = 0.0
    blocked = False
    dll_hits = 0

    limit = rules.max_loss_limit
    dll = rules.daily_loss_limit if rules.rta_enabled else None

    for i in range(start, min(n, start + max_days)):
        d = days[i]
        day_low = d.low * contracts
        day_final = d.final * contracts
        day_mdd = d.max_dd * contracts

        # --- daily loss limit, evaluated on the intraday path -------------
        dll_triggered = dll is not None and day_low <= -dll
        if dll_triggered:
            dll_hits += 1
            if dll_action == "fail":
                return CombineOutcome(False, True, "dll", i - start + 1, balance,
                                      peak_profit, best_day, winning_days,
                                      _ratio(best_day, balance), blocked, dll_hits)
            # Locked out: the day ends at the limit.
            day_final = -dll
            day_low = max(day_low, -dll)

        # --- maximum loss limit ------------------------------------------
        # Breach if the incoming peak binds, or a within-day peak binds.
        if balance + day_low <= mll_floor:
            return CombineOutcome(False, True, "mll", i - start + 1, balance,
                                  peak_profit, best_day, winning_days,
                                  _ratio(best_day, balance), blocked, dll_hits)
        if rules.trailing_basis == "intraday_unrealized" and day_mdd >= limit:
            return CombineOutcome(False, True, "mll", i - start + 1, balance,
                                  peak_profit, best_day, winning_days,
                                  _ratio(best_day, balance), blocked, dll_hits)

        # --- settle the day ----------------------------------------------
        balance += day_final
        peak_profit = max(peak_profit, balance)
        if day_final >= rules.min_winning_day_amount:
            winning_days += 1
        best_day = max(best_day, day_final)

        # --- trail the floor ---------------------------------------------
        if rules.trailing_basis == "intraday_unrealized":
            peak = max(peak, balance, d.high * contracts + (balance - day_final))
        else:
            peak = max(peak, balance)
        mll_floor = trail_floor(mll_floor, peak, rules)

        # --- pass conditions ---------------------------------------------
        # Three separate gates. Keeping them separate matters for diagnosis:
        # "target reached but held back by the 50% rule" is a different problem
        # from "not enough winning days yet", and they call for different fixes.
        if balance >= rules.profit_target:
            ratio = _ratio(best_day, balance)
            consistency_ok = ratio <= rules.consistency_pct
            days_ok = winning_days >= rules.min_winning_days
            if consistency_ok and days_ok:
                return CombineOutcome(True, False, None, i - start + 1, balance,
                                      peak_profit, best_day, winning_days, ratio, blocked, dll_hits)
            if not consistency_ok:
                blocked = True   # target met but the 50% rule is holding us back

    return CombineOutcome(False, False, None, min(n - start, max_days), balance,
                          peak_profit, best_day, winning_days,
                          _ratio(best_day, balance), blocked, dll_hits)


def trail_floor(current_floor: float, peak: float, rules: PropFirmRules) -> float:
    """Advance the maximum-loss floor after a day settles.

    Shared by the backtest and the live bot on purpose: if the two disagreed
    about where the floor sits, the bot would be risking against a different
    limit than the one that was measured.
    """
    candidate = peak - rules.max_loss_limit
    if rules.mll_locks_at_start_balance:
        # Once the limit reaches the starting balance it stops trailing.
        candidate = min(candidate, 0.0)
    return max(current_floor, candidate)


def _ratio(best_day: float, total: float) -> float:
    return float(best_day / total) if total > 0 else float("inf")


def required_profit_for_consistency(best_day: float, pct: float) -> float:
    """Total profit needed before a given best day satisfies the rule."""
    return best_day / pct if pct > 0 else float("inf")
