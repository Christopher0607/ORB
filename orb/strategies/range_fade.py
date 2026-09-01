"""Fade the opening-range edges, but only on quiet days.

Reversion needs a range to revert inside. ``ctx["atr_ratio"]`` compares today's
opening ATR against a trailing median built from earlier sessions only, so
filtering on it selects likely range days without looking ahead. On a trend day
this strategy is exactly wrong, which is what the filter is for.
"""
from __future__ import annotations

import numpy as np

from ..config import RTH_CLOSE_MIN, RTH_OPEN_MIN
from ..data import Session
from ..engine import Signal
from ._helpers import atr_at_or_before, opening_range
from .base import Strategy


class RangeFadeStrategy(Strategy):
    name = "range_fade"

    def __init__(self, or_minutes: int = 30, max_atr_ratio: float = 0.9,
                 stop_atr: float = 1.5, target_mode: str = "midpoint",
                 max_hold_minutes: int | None = 240,
                 latest_entry_minute: int = 14 * 60 + 30,
                 direction_mode: str = "both"):
        self.or_minutes = or_minutes
        self.max_atr_ratio = max_atr_ratio      # only quiet days
        self.stop_atr = stop_atr
        self.target_mode = target_mode
        self.max_hold_minutes = max_hold_minutes
        self.latest_entry_minute = latest_entry_minute
        self.direction_mode = direction_mode

    @property
    def decision_minute(self) -> int:
        return RTH_CLOSE_MIN

    def generate(self, session: Session) -> Signal | None:
        ratio = session.ctx.get("atr_ratio", float("nan"))
        if not np.isfinite(ratio) or ratio > self.max_atr_ratio:
            return None
        rng = opening_range(session, self.or_minutes)
        if rng is None:
            return None
        orh, orl = rng
        mid = (orh + orl) / 2.0

        mins, high, low, close = (session.m1_mins, session.m1_high,
                                  session.m1_low, session.m1_close)
        idx = np.flatnonzero(mins >= RTH_OPEN_MIN + self.or_minutes)
        if len(idx) < 30:
            return None

        for i in idx:
            if mins[i] > self.latest_entry_minute:
                return None
            direction = 0
            if high[i] >= orh:
                direction = -1
            elif low[i] <= orl:
                direction = 1
            if direction == 0:
                continue
            if self.direction_mode == "long" and direction != 1:
                continue
            if self.direction_mode == "short" and direction != -1:
                continue

            atr = atr_at_or_before(session, int(mins[i]))
            if not np.isfinite(atr) or atr <= 0:
                continue
            # Assume a touch fill at the edge rather than the bar's close.
            entry = orh if direction < 0 else orl
            target = mid if self.target_mode == "midpoint" else (orl if direction < 0 else orh)
            stop = entry - direction * self.stop_atr * atr
            return Signal(direction=direction, entry_minute=int(mins[i]),
                          entry_price=float(entry), stop_price=stop,
                          target_price=float(target),
                          max_hold_minutes=self.max_hold_minutes,
                          risk_points=self.stop_atr * atr,
                          meta={"atr": atr, "atr_ratio": ratio,
                                "or_high": orh, "or_low": orl})
        return None

    def describe(self) -> dict:
        return {"name": self.name, "or_minutes": self.or_minutes,
                "max_atr_ratio": self.max_atr_ratio, "stop_atr": self.stop_atr,
                "target_mode": self.target_mode,
                "max_hold_minutes": self.max_hold_minutes,
                "direction_mode": self.direction_mode}
