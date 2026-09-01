"""Fade a stretch away from session VWAP.

The momentum families all share one shape: rare large winners paying for
frequent full-stop losses. This is the opposite bet -- price that has run a
long way from the session's volume-weighted average is assumed to come back,
so the target is near and the stop is far. That produces a high win rate and a
payoff ratio below one by construction, which is the profile worth testing
against the prop-firm rules rather than against expectancy.
"""
from __future__ import annotations

import numpy as np

from ..config import RTH_CLOSE_MIN, RTH_OPEN_MIN
from ..data import Session
from ..engine import Signal
from ._helpers import atr_at_or_before, running_vwap
from .base import Strategy


class VwapRevertStrategy(Strategy):
    name = "vwap_revert"

    def __init__(self, stretch_atr: float = 1.5, stop_atr: float = 2.0,
                 target_frac: float = 1.0, max_hold_minutes: int | None = 180,
                 start_after_minutes: int = 15, latest_entry_minute: int = 14 * 60,
                 direction_mode: str = "both"):
        self.stretch_atr = stretch_atr        # how far from VWAP before we fade
        self.stop_atr = stop_atr              # stop beyond the extreme
        self.target_frac = target_frac        # 1.0 = all the way back to VWAP
        self.max_hold_minutes = max_hold_minutes
        self.start_after_minutes = start_after_minutes
        self.latest_entry_minute = latest_entry_minute
        self.direction_mode = direction_mode

    @property
    def decision_minute(self) -> int:
        return RTH_CLOSE_MIN

    def generate(self, session: Session) -> Signal | None:
        if session.n_bars < 60:
            return None
        vwap = running_vwap(session)
        mins = session.m1_mins
        close = session.m1_close

        first = RTH_OPEN_MIN + self.start_after_minutes
        for i in range(len(mins)):
            if mins[i] < first or mins[i] > self.latest_entry_minute:
                continue
            atr = atr_at_or_before(session, int(mins[i]))
            if not np.isfinite(atr) or atr <= 0:
                continue
            gap = float(close[i]) - float(vwap[i])
            if abs(gap) < self.stretch_atr * atr:
                continue

            # Stretched above VWAP -> sell it; below -> buy it.
            direction = -1 if gap > 0 else 1
            if self.direction_mode == "long" and direction != 1:
                continue
            if self.direction_mode == "short" and direction != -1:
                continue

            entry = float(close[i])
            target = entry + direction * abs(gap) * self.target_frac
            stop = entry - direction * self.stop_atr * atr
            return Signal(direction=direction, entry_minute=int(mins[i]),
                          entry_price=entry, stop_price=stop, target_price=target,
                          max_hold_minutes=self.max_hold_minutes,
                          risk_points=self.stop_atr * atr,
                          meta={"atr": atr, "vwap": float(vwap[i]), "stretch": gap})
        return None

    def describe(self) -> dict:
        return {"name": self.name, "stretch_atr": self.stretch_atr,
                "stop_atr": self.stop_atr, "target_frac": self.target_frac,
                "max_hold_minutes": self.max_hold_minutes,
                "direction_mode": self.direction_mode}
