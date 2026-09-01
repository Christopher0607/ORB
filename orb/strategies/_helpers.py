"""Shared helpers for strategies that scan through the session.

Strategies that decide at a fixed minute get their no-lookahead guarantee from
the engine, which truncates the session before calling them. Strategies that
scan for a trigger cannot work that way -- they need the later bars in order to
find the trigger at all -- so they must be causal by construction instead:
every quantity used to size a trade is computed from bars at or before the
trigger. These helpers exist so that rule is applied the same way each time.
"""
from __future__ import annotations

import numpy as np

from ..data import Session


def running_vwap(session: Session) -> np.ndarray:
    """Session VWAP evaluated bar by bar, so ``vwap[i]`` uses only bars 0..i."""
    typical = (session.m1_high + session.m1_low + session.m1_close) / 3.0
    vol = session.m1_volume.astype(float)
    cv = np.cumsum(vol)
    cpv = np.cumsum(typical * vol)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(cv > 0, cpv / np.maximum(cv, 1e-9), typical)
    return out


def atr_at_or_before(session: Session, minute: int) -> float:
    """ATR14 from the most recent 5-minute bar that has already closed."""
    idx = np.flatnonzero(session.m5_mins <= minute)
    if len(idx) == 0:
        return float("nan")
    return float(session.m5_atr14[idx[-1]])


def opening_range(session: Session, minutes: int) -> tuple[float, float] | None:
    from ..config import RTH_OPEN_MIN
    m = session.m1_mins < RTH_OPEN_MIN + minutes
    if m.sum() < minutes:
        return None
    hi, lo = float(session.m1_high[m].max()), float(session.m1_low[m].min())
    return (hi, lo) if hi > lo else None
