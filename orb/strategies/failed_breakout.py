"""Fade a breakout that fails back into the opening range.

The premise is the mirror of the ORB family: if the breakout works, ORB pays;
if it fails, the traders who chased it are trapped and unwinding them is the
trade. Because the reference levels are the range edges rather than a
volatility multiple, the target is close and the win rate should be high.
"""
from __future__ import annotations

import numpy as np

from ..config import RTH_CLOSE_MIN, RTH_OPEN_MIN
from ..data import Session
from ..engine import Signal
from ._helpers import atr_at_or_before, opening_range
from .base import Strategy


class FailedBreakoutStrategy(Strategy):
    name = "failed_breakout"

    def __init__(self, or_minutes: int = 15, stop_atr: float = 1.5,
                 target_mode: str = "midpoint", max_hold_minutes: int | None = 240,
                 latest_entry_minute: int = 14 * 60 + 30,
                 direction_mode: str = "both"):
        self.or_minutes = or_minutes
        self.stop_atr = stop_atr
        self.target_mode = target_mode      # midpoint | opposite
        self.max_hold_minutes = max_hold_minutes
        self.latest_entry_minute = latest_entry_minute
        self.direction_mode = direction_mode

    @property
    def decision_minute(self) -> int:
        return RTH_CLOSE_MIN

    def generate(self, session: Session) -> Signal | None:
        rng = opening_range(session, self.or_minutes)
        if rng is None:
            return None
        orh, orl = rng
        mid = (orh + orl) / 2.0

        mins, high, low, close = (session.m1_mins, session.m1_high,
                                  session.m1_low, session.m1_close)
        after = mins >= RTH_OPEN_MIN + self.or_minutes
        idx = np.flatnonzero(after)
        if len(idx) < 30:
            return None

        broke_up = broke_down = False
        for i in idx:
            if mins[i] > self.latest_entry_minute:
                return None
            # Track whether the range has been exceeded at all.
            if high[i] > orh:
                broke_up = True
            if low[i] < orl:
                broke_down = True

            # A close back inside after a break is the failure we are fading.
            inside = orl < close[i] < orh
            if not inside:
                continue
            direction = 0
            if broke_up and not broke_down:
                direction = -1
            elif broke_down and not broke_up:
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

            entry = float(close[i])
            target = mid if self.target_mode == "midpoint" else (orl if direction < 0 else orh)
            if (direction > 0 and target <= entry) or (direction < 0 and target >= entry):
                continue        # already past the target; nothing to fade
            stop = entry - direction * self.stop_atr * atr
            return Signal(direction=direction, entry_minute=int(mins[i]),
                          entry_price=entry, stop_price=stop, target_price=float(target),
                          max_hold_minutes=self.max_hold_minutes,
                          risk_points=self.stop_atr * atr,
                          meta={"atr": atr, "or_high": orh, "or_low": orl})
        return None

    def describe(self) -> dict:
        return {"name": self.name, "or_minutes": self.or_minutes,
                "stop_atr": self.stop_atr, "target_mode": self.target_mode,
                "max_hold_minutes": self.max_hold_minutes,
                "direction_mode": self.direction_mode}
