"""Session VWAP reclaim / loss, evaluated once at a fixed decision minute."""
from __future__ import annotations

import numpy as np

from ..config import RTH_OPEN_MIN
from ..data import Session
from ..engine import Signal
from .base import Strategy


class VwapReclaimStrategy(Strategy):
    name = "vwap"

    def __init__(self, decide_after_minutes: int = 30, stop_atr: float = 1.0,
                 max_hold_minutes: int | None = 360, direction_mode: str = "both"):
        self.decide_after_minutes = decide_after_minutes
        self.stop_atr = stop_atr
        self.max_hold_minutes = max_hold_minutes
        self.direction_mode = direction_mode

    @property
    def decision_minute(self) -> int:
        return RTH_OPEN_MIN + self.decide_after_minutes - 1

    def generate(self, session: Session) -> Signal | None:
        if session.n_bars == 0:
            return None
        typical = (session.m1_high + session.m1_low + session.m1_close) / 3.0
        vol = session.m1_volume.astype(float)
        if vol.sum() <= 0:
            return None
        vwap = float((typical * vol).sum() / vol.sum())

        i = session.m5_bar_at(self.decision_minute - 4)
        atr = float(session.m5_atr14[i]) if i is not None else float("nan")
        if not np.isfinite(atr) or atr <= 0:
            return None

        close = float(session.m1_close[-1])
        direction = 1 if close > vwap else (-1 if close < vwap else 0)
        if direction == 0:
            return None
        if self.direction_mode == "long" and direction != 1:
            return None
        if self.direction_mode == "short" and direction != -1:
            return None
        stop = close - direction * self.stop_atr * atr
        return Signal(direction=direction, entry_minute=self.decision_minute,
                      entry_price=close, stop_price=stop,
                      max_hold_minutes=self.max_hold_minutes,
                      risk_points=self.stop_atr * atr,
                      meta={"vwap": vwap, "atr": atr})

    def describe(self) -> dict:
        return {"name": self.name, "decide_after_minutes": self.decide_after_minutes,
                "stop_atr": self.stop_atr, "max_hold_minutes": self.max_hold_minutes,
                "direction_mode": self.direction_mode}
