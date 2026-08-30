"""Opening Range Breakout.

Build a range from the first N minutes of the session, then trade the first
one-minute close outside it. The stop is either the opposite edge of the range
or a multiple of the range width.
"""
from __future__ import annotations

import numpy as np

from ..config import RTH_CLOSE_MIN, RTH_OPEN_MIN
from ..data import Session
from ..engine import Signal
from .base import Strategy


class ORBStrategy(Strategy):
    name = "orb"

    def __init__(self, or_minutes: int = 15, direction_mode: str = "both",
                 stop_mode: str = "range_edge", stop_mult: float = 1.0,
                 target_r: float | None = None, max_hold_minutes: int | None = None,
                 confirm_close: bool = True):
        self.or_minutes = or_minutes
        self.direction_mode = direction_mode
        self.stop_mode = stop_mode          # range_edge | range_mult
        self.stop_mult = stop_mult
        self.target_r = target_r
        self.max_hold_minutes = max_hold_minutes
        self.confirm_close = confirm_close

    @property
    def decision_minute(self) -> int:
        # The breakout can happen any time after the range completes, so the
        # strategy needs the rest of the session to find the trigger bar.
        return RTH_CLOSE_MIN

    def generate(self, session: Session) -> Signal | None:
        opening = session.m1_mins < RTH_OPEN_MIN + self.or_minutes
        if opening.sum() < self.or_minutes:
            return None
        orh = float(session.m1_high[opening].max())
        orl = float(session.m1_low[opening].min())
        rng = orh - orl
        if not np.isfinite(rng) or rng <= 0:
            return None

        post = ~opening
        if post.sum() < 30:
            return None
        idx = np.flatnonzero(post)
        closes = session.m1_close[idx]
        highs, lows = session.m1_high[idx], session.m1_low[idx]

        if self.confirm_close:
            up, dn = closes > orh, closes < orl
        else:
            up, dn = highs > orh, lows < orl
        iu = int(np.argmax(up)) if up.any() else 10 ** 9
        idn = int(np.argmax(dn)) if dn.any() else 10 ** 9
        if iu == idn == 10 ** 9:
            return None

        direction = 1 if iu < idn else -1
        k = min(iu, idn)
        if self.direction_mode == "long" and direction != 1:
            return None
        if self.direction_mode == "short" and direction != -1:
            return None

        entry_minute = int(session.m1_mins[idx[k]])
        entry_price = float(closes[k]) if self.confirm_close else (orh if direction > 0 else orl)

        if self.stop_mode == "range_edge":
            stop = orl if direction > 0 else orh
            risk = abs(entry_price - stop)
        else:
            risk = rng * self.stop_mult
            stop = entry_price - direction * risk
        if risk <= 0:
            return None

        target = entry_price + direction * self.target_r * risk if self.target_r else None
        return Signal(direction=direction, entry_minute=entry_minute,
                      entry_price=entry_price, stop_price=stop, target_price=target,
                      max_hold_minutes=self.max_hold_minutes, risk_points=risk,
                      meta={"or_range": rng, "or_high": orh, "or_low": orl})

    def describe(self) -> dict:
        return {"name": self.name, "or_minutes": self.or_minutes,
                "direction_mode": self.direction_mode, "stop_mode": self.stop_mode,
                "stop_mult": self.stop_mult, "target_r": self.target_r,
                "max_hold_minutes": self.max_hold_minutes}
