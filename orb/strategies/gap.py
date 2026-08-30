"""Overnight gap continuation or fade, measured against the prior RTH close."""
from __future__ import annotations

import numpy as np

from ..config import RTH_OPEN_MIN
from ..data import Session
from ..engine import Signal
from .base import Strategy


class GapStrategy(Strategy):
    name = "gap"

    def __init__(self, mode: str = "continuation", min_gap_atr: float = 0.5,
                 max_gap_atr: float | None = None, stop_atr: float | None = 1.0,
                 max_hold_minutes: int | None = 360, signal_bar_minutes: int = 5):
        self.mode = mode                     # continuation | fade
        self.min_gap_atr = min_gap_atr
        self.max_gap_atr = max_gap_atr
        self.stop_atr = stop_atr
        self.max_hold_minutes = max_hold_minutes
        self.signal_bar_minutes = signal_bar_minutes

    @property
    def decision_minute(self) -> int:
        return RTH_OPEN_MIN + self.signal_bar_minutes - 1

    def generate(self, session: Session) -> Signal | None:
        i = session.m5_bar_at(RTH_OPEN_MIN + self.signal_bar_minutes - 5)
        if i is None or not np.isfinite(session.prev_close):
            return None
        atr = float(session.m5_atr14[i])
        close = float(session.m5_close[i])
        if not np.isfinite(atr) or atr <= 0:
            return None

        gap = float(session.m5_open[0]) - session.prev_close
        gap_atr = abs(gap) / atr
        if gap_atr < self.min_gap_atr:
            return None
        if self.max_gap_atr is not None and gap_atr > self.max_gap_atr:
            return None

        sign = 1 if gap > 0 else -1
        direction = sign if self.mode == "continuation" else -sign
        stop = close - direction * self.stop_atr * atr if self.stop_atr else None
        risk = self.stop_atr * atr if self.stop_atr else atr
        return Signal(direction=direction, entry_minute=self.decision_minute,
                      entry_price=close, stop_price=stop,
                      max_hold_minutes=self.max_hold_minutes, risk_points=risk,
                      meta={"gap": gap, "gap_atr": gap_atr, "atr": atr})

    def describe(self) -> dict:
        return {"name": self.name, "mode": self.mode, "min_gap_atr": self.min_gap_atr,
                "max_gap_atr": self.max_gap_atr, "stop_atr": self.stop_atr,
                "max_hold_minutes": self.max_hold_minutes}
