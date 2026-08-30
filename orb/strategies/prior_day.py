"""Break of the prior session's RTH high or low."""
from __future__ import annotations

import numpy as np

from ..config import RTH_CLOSE_MIN, RTH_OPEN_MIN
from ..data import Session
from ..engine import Signal
from .base import Strategy


class PriorDayBreakStrategy(Strategy):
    name = "prior_day"

    def __init__(self, direction_mode: str = "both", stop_atr: float = 1.0,
                 max_hold_minutes: int | None = 360, start_after_minutes: int = 5):
        self.direction_mode = direction_mode
        self.stop_atr = stop_atr
        self.max_hold_minutes = max_hold_minutes
        self.start_after_minutes = start_after_minutes

    @property
    def decision_minute(self) -> int:
        return RTH_CLOSE_MIN

    def generate(self, session: Session) -> Signal | None:
        if not (np.isfinite(session.prev_high) and np.isfinite(session.prev_low)):
            return None
        i0 = session.m5_bar_at(RTH_OPEN_MIN)
        if i0 is None:
            return None
        atr = float(session.m5_atr14[i0])
        if not np.isfinite(atr) or atr <= 0:
            return None

        after = session.m1_mins >= RTH_OPEN_MIN + self.start_after_minutes
        idx = np.flatnonzero(after)
        if len(idx) < 30:
            return None
        closes = session.m1_close[idx]
        up, dn = closes > session.prev_high, closes < session.prev_low
        iu = int(np.argmax(up)) if up.any() else 10 ** 9
        idn = int(np.argmax(dn)) if dn.any() else 10 ** 9
        if iu == idn == 10 ** 9:
            return None
        direction = 1 if iu < idn else -1
        if self.direction_mode == "long" and direction != 1:
            return None
        if self.direction_mode == "short" and direction != -1:
            return None
        k = min(iu, idn)
        entry_price = float(closes[k])
        stop = entry_price - direction * self.stop_atr * atr
        return Signal(direction=direction, entry_minute=int(session.m1_mins[idx[k]]),
                      entry_price=entry_price, stop_price=stop,
                      max_hold_minutes=self.max_hold_minutes,
                      risk_points=self.stop_atr * atr,
                      meta={"prev_high": session.prev_high, "prev_low": session.prev_low})

    def describe(self) -> dict:
        return {"name": self.name, "direction_mode": self.direction_mode,
                "stop_atr": self.stop_atr, "max_hold_minutes": self.max_hold_minutes}
