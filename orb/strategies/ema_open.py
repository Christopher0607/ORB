"""EMA-relative opening-bar momentum -- the primary candidate.

The rule, in its simplest form: take the first five-minute bar of the New York
session. If it closes above EMA12, go long; below, go short. Hold for up to six
hours.

Timing detail that matters. The 09:30 five-minute bar closes at 09:35, so the
decision minute is 09:34 (the last one-minute bar whose data is contained in
that five-minute bar) and the fill is its close. The first bar that can move
against the position is 09:35, which is exactly what the engine assumes.
"""
from __future__ import annotations

import numpy as np

from ..config import RTH_OPEN_MIN
from ..data import Session
from ..engine import Signal
from .base import Strategy


class EmaOpenStrategy(Strategy):
    name = "ema_open"

    def __init__(self, ema_period: int = 12, signal_bar_minutes: int = 5,
                 direction_mode: str = "both", stop_atr: float | None = 1.0,
                 target_atr: float | None = None, max_hold_minutes: int | None = 360,
                 atr_ratio_min: float | None = None, atr_ratio_max: float | None = None,
                 min_body_atr: float | None = None,
                 scale_out: tuple = (), breakeven_at_r: float | None = None,
                 trail_after_r: float | None = None,
                 trail_distance_r: float | None = None):
        if signal_bar_minutes % 5:
            raise ValueError("signal_bar_minutes must be a multiple of 5")
        self.ema_period = ema_period
        self.signal_bar_minutes = signal_bar_minutes
        self.direction_mode = direction_mode
        self.stop_atr = stop_atr
        self.target_atr = target_atr
        self.max_hold_minutes = max_hold_minutes
        self.atr_ratio_min = atr_ratio_min
        self.atr_ratio_max = atr_ratio_max
        self.min_body_atr = min_body_atr
        # Exit shaping: moves the trade along the win-rate / payoff curve.
        self.scale_out = tuple(scale_out)
        self.breakeven_at_r = breakeven_at_r
        self.trail_after_r = trail_after_r
        self.trail_distance_r = trail_distance_r

    @property
    def decision_minute(self) -> int:
        # Last 1m bar contained in the signal 5m bar.
        return RTH_OPEN_MIN + self.signal_bar_minutes - 1

    @property
    def _signal_bar_start(self) -> int:
        return RTH_OPEN_MIN + self.signal_bar_minutes - 5

    def generate(self, session: Session) -> Signal | None:
        i = session.m5_bar_at(self._signal_bar_start)
        if i is None:
            return None

        ema_arr = session.m5_emas.get(self.ema_period)
        if ema_arr is None:
            ema_arr = session.m5_ema12 if self.ema_period == 12 else None
        if ema_arr is None or i >= len(ema_arr):
            return None

        close = float(session.m5_close[i])
        ema = float(ema_arr[i])
        atr = float(session.m5_atr14[i])
        if not np.isfinite(close) or not np.isfinite(ema) or not np.isfinite(atr) or atr <= 0:
            return None

        direction = 1 if close > ema else (-1 if close < ema else 0)
        if direction == 0:
            return None
        if self.direction_mode == "long" and direction != 1:
            return None
        if self.direction_mode == "short" and direction != -1:
            return None

        # Optional filters -----------------------------------------------
        if self.min_body_atr is not None:
            if abs(close - ema) < self.min_body_atr * atr:
                return None
        ratio = session.ctx.get("atr_ratio", float("nan"))
        if self.atr_ratio_min is not None:
            if not np.isfinite(ratio) or ratio < self.atr_ratio_min:
                return None
        if self.atr_ratio_max is not None:
            if not np.isfinite(ratio) or ratio > self.atr_ratio_max:
                return None

        stop = close - direction * self.stop_atr * atr if self.stop_atr else None
        target = close + direction * self.target_atr * atr if self.target_atr else None
        risk = self.stop_atr * atr if self.stop_atr else atr

        return Signal(
            direction=direction,
            entry_minute=self.decision_minute,
            entry_price=close,
            stop_price=stop,
            target_price=target,
            max_hold_minutes=self.max_hold_minutes,
            risk_points=risk,
            scale_out=self.scale_out,
            breakeven_at_r=self.breakeven_at_r,
            trail_after_r=self.trail_after_r,
            trail_distance_r=self.trail_distance_r,
            meta={"atr": atr, "ema_gap": close - ema, "atr_ratio": ratio},
        )

    def describe(self) -> dict:
        return {
            "name": self.name, "ema_period": self.ema_period,
            "signal_bar_minutes": self.signal_bar_minutes,
            "direction_mode": self.direction_mode, "stop_atr": self.stop_atr,
            "target_atr": self.target_atr, "max_hold_minutes": self.max_hold_minutes,
            "atr_ratio_min": self.atr_ratio_min, "atr_ratio_max": self.atr_ratio_max,
            "min_body_atr": self.min_body_atr, "scale_out": self.scale_out,
            "breakeven_at_r": self.breakeven_at_r,
            "trail_after_r": self.trail_after_r,
            "trail_distance_r": self.trail_distance_r,
        }
