"""Turn live 5-minute bars into the same :class:`orb.data.Session` the backtest
consumes, so the live signal is produced by the backtested code itself.

The alternative -- reimplementing the entry rule against a live feed -- is the
classic way a strategy that tested well ends up trading something subtly
different. Here ``EmaOpenStrategy.generate`` is called with the same inputs it
saw in the backtest, and only the plumbing around it is new.

Two details are load-bearing:

* EMA and ATR are computed over the **24-hour continuous** series and only then
  sliced to the New York session. An RTH-only EMA is a different number and
  would silently change the signal.
* The session handed to the strategy is truncated at the decision minute by the
  engine, so no future bar can leak in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from orb.config import RTH_CLOSE_MIN, RTH_OPEN_MIN
from orb.data import EMA_PERIODS, Session, atr_wilder_sma_seeded, ema_sma_seeded

BAR_COLUMNS = ("t", "o", "h", "l", "c", "v")


def bars_to_frame(bars: list[dict]) -> pd.DataFrame:
    """Normalise the API's bar payload into the frame shape the rest expects."""
    if not bars:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(bars)
    missing = [c for c in BAR_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"bar payload missing {missing}; got {list(df.columns)}")
    out = pd.DataFrame({
        "ts": pd.to_datetime(df["t"], utc=True),
        "open": df["o"].astype(float),
        "high": df["h"].astype(float),
        "low": df["l"].astype(float),
        "close": df["c"].astype(float),
        "volume": df["v"].astype("int64"),
    })
    out = out.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    return out


def decorate(df: pd.DataFrame) -> pd.DataFrame:
    et = df["ts"].dt.tz_convert("America/New_York")
    df = df.copy()
    df["et"] = et
    df["date"] = et.dt.normalize()
    df["mins"] = et.dt.hour * 60 + et.dt.minute
    df["year"] = et.dt.year
    return df


def add_indicators(df: pd.DataFrame,
                   ema_periods: tuple[int, ...] = EMA_PERIODS,
                   atr_period: int = 14) -> pd.DataFrame:
    """Attach EMA and ATR over the whole (24-hour) frame, before any slicing."""
    df = df.copy()
    close = df["close"].to_numpy(dtype=float)
    for p in ema_periods:
        df[f"ema{p}"] = ema_sma_seeded(close, p)
    df["ema12"] = df.get("ema12", ema_sma_seeded(close, 12))
    df["atr14"] = atr_wilder_sma_seeded(
        df["high"].to_numpy(dtype=float),
        df["low"].to_numpy(dtype=float),
        close, atr_period)
    return df


def _naive_day(ts) -> pd.Timestamp:
    """Normalise a date to tz-naive midnight, accepting aware or naive input."""
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        t = t.tz_localize(None)
    return t.normalize()


def build_live_session(m5: pd.DataFrame, trade_date: pd.Timestamp,
                       m1: pd.DataFrame | None = None) -> Session | None:
    """Build the Session for ``trade_date`` from a multi-day 24-hour 5m frame.

    ``m5`` must already carry the indicator columns (call :func:`add_indicators`
    on the full history first). Returns ``None`` when the day has no 09:30 bar,
    which is how a holiday or a data gap shows up.
    """
    if m5.empty:
        return None
    if "mins" not in m5.columns:
        m5 = decorate(m5)
    day = _naive_day(trade_date)

    same_day = m5["date"].dt.tz_localize(None).dt.normalize() == day
    rth = m5[same_day & (m5["mins"] >= RTH_OPEN_MIN) & (m5["mins"] < RTH_CLOSE_MIN)]
    rth = rth.sort_values("mins")
    if rth.empty or RTH_OPEN_MIN not in set(rth["mins"].tolist()):
        return None

    if m1 is not None and not m1.empty:
        if "mins" not in m1.columns:
            m1 = decorate(m1)
        same1 = m1["date"].dt.tz_localize(None).dt.normalize() == day
        r1 = m1[same1 & (m1["mins"] >= RTH_OPEN_MIN) & (m1["mins"] < RTH_CLOSE_MIN)]
        r1 = r1.sort_values("mins")
    else:
        r1 = rth        # signal generation never reads the 1m arrays

    emas = {p: rth[f"ema{p}"].to_numpy() for p in EMA_PERIODS if f"ema{p}" in rth.columns}
    return Session(
        date=day, year=int(day.year),
        m1_mins=r1["mins"].to_numpy(), m1_open=r1["open"].to_numpy(),
        m1_high=r1["high"].to_numpy(), m1_low=r1["low"].to_numpy(),
        m1_close=r1["close"].to_numpy(),
        m1_volume=r1["volume"].to_numpy(),
        m5_mins=rth["mins"].to_numpy(), m5_open=rth["open"].to_numpy(),
        m5_high=rth["high"].to_numpy(), m5_low=rth["low"].to_numpy(),
        m5_close=rth["close"].to_numpy(),
        m5_ema12=rth["ema12"].to_numpy(), m5_atr14=rth["atr14"].to_numpy(),
        m5_emas=emas,
        ctx={"atr_ratio": float("nan")},
    )


def session_bar_count(m5: pd.DataFrame, trade_date: pd.Timestamp) -> int:
    """How many 5-minute bars the feed returned for that calendar day.

    A full electronic session is roughly 276; anything near 78 means the feed
    is regular-hours only and the indicators will be wrong.
    """
    if m5.empty:
        return 0
    if "date" not in m5.columns:
        m5 = decorate(m5)
    day = _naive_day(trade_date)
    return int((m5["date"].dt.tz_localize(None).dt.normalize() == day).sum())
