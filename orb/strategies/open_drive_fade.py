"""Fade an outsized opening bar.

Same decision minute as the momentum strategy this project settled on, and the
opposite conclusion: where that one reads a strong opening bar as the start of
a move, this reads an unusually large one as exhaustion. Running both over the
same sessions is the cleanest way to see whether the opening bar carries
continuation or reversion information -- they cannot both be right.
"""
from __future__ import annotations

import numpy as np

from ..config import RTH_OPEN_MIN
from ..data import Session
from ..engine import Signal
from .base import Strategy


class OpenDriveFadeStrategy(Strategy):
    name = "open_drive_fade"

    def __init__(self, min_drive_atr: float = 1.0, stop_atr: float = 2.0,
                 target_atr: float = 1.0, max_hold_minutes: int | None = 180,
                 signal_bar_minutes: int = 5, use_body: bool = True):
        self.min_drive_atr = min_drive_atr
        self.stop_atr = stop_atr
        self.target_atr = target_atr
        self.max_hold_minutes = max_hold_minutes
        self.signal_bar_minutes = signal_bar_minutes
        self.use_body = use_body            # body (open->close) vs full range

    @property
    def decision_minute(self) -> int:
        return RTH_OPEN_MIN + self.signal_bar_minutes - 1

    def generate(self, session: Session) -> Signal | None:
        i = session.m5_bar_at(RTH_OPEN_MIN + self.signal_bar_minutes - 5)
        if i is None:
            return None
        atr = float(session.m5_atr14[i])
        o, c = float(session.m5_open[i]), float(session.m5_close[i])
        h, l = float(session.m5_high[i]), float(session.m5_low[i])
        if not np.isfinite(atr) or atr <= 0:
            return None

        drive = (c - o) if self.use_body else (h - l) * (1 if c >= o else -1)
        if abs(drive) < self.min_drive_atr * atr:
            return None

        direction = -1 if drive > 0 else 1      # fade the drive
        entry = c
        stop = entry - direction * self.stop_atr * atr
        target = entry + direction * self.target_atr * atr
        return Signal(direction=direction, entry_minute=self.decision_minute,
                      entry_price=entry, stop_price=stop, target_price=target,
                      max_hold_minutes=self.max_hold_minutes,
                      risk_points=self.stop_atr * atr,
                      meta={"atr": atr, "drive": drive, "drive_atr": abs(drive) / atr})

    def describe(self) -> dict:
        return {"name": self.name, "min_drive_atr": self.min_drive_atr,
                "stop_atr": self.stop_atr, "target_atr": self.target_atr,
                "max_hold_minutes": self.max_hold_minutes, "use_body": self.use_body}
