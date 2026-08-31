"""Data loading, session slicing and integrity checks.

The raw feed is Databento ``GLBX.MDP3`` / ``NQ.v.0`` (volume-ranked continuous
contract). Timestamps are UTC bar-open times; everything downstream works in
``America/New_York`` because the New York session boundaries are what the
strategies key off, and ``zoneinfo`` handles the DST shift for us.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig, RTH_CLOSE_MIN, RTH_OPEN_MIN

DEFAULT_DATA_DIR = os.environ.get(
    "ORB_DATA_DIR",
    "/root/.claude/uploads/6a4e6ca6-6c6c-5047-98f6-6521f973dc10",
)
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"

# Row counts published in the data README; used as an integrity check.
EXPECTED_1M_ROWS = 4_806_377
EXPECTED_5M_ROWS = 989_324
EMA_PERIODS = (8, 12, 21, 50)


def _read_and_concat(paths: list[Path]) -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    df = df.sort_values("ts").reset_index(drop=True)
    return df


def load_raw(data_dir: str | Path = DEFAULT_DATA_DIR, use_cache: bool = True
             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(one_minute, five_minute)`` frames covering the whole history."""
    data_dir = Path(data_dir)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    c1, c5 = CACHE_DIR / "nq_1m.parquet", CACHE_DIR / "nq_5m.parquet"

    if use_cache and c1.exists() and c5.exists():
        return pd.read_parquet(c1), pd.read_parquet(c5)

    p1 = sorted(data_dir.glob("*1m*.parquet"))
    p5 = sorted(data_dir.glob("*5m*.parquet"))
    if not p1 or not p5:
        raise FileNotFoundError(
            f"no 1m/5m parquet files under {data_dir}. "
            "Set ORB_DATA_DIR to the directory holding the Databento exports."
        )
    d1, d5 = _read_and_concat(p1), _read_and_concat(p5)
    d1 = _decorate(d1)
    d5 = _decorate(d5)
    # Extra EMA lengths, computed on the 24h series before any RTH slicing.
    d5 = add_emas(d5)
    if use_cache:
        d1.to_parquet(c1, compression="zstd")
        d5.to_parquet(c5, compression="zstd")
    return d1, d5


def _decorate(df: pd.DataFrame) -> pd.DataFrame:
    """Add New York local-time helper columns."""
    et = df["ts"].dt.tz_convert("America/New_York")
    df["et"] = et
    df["date"] = et.dt.normalize()
    df["mins"] = et.dt.hour * 60 + et.dt.minute
    df["year"] = et.dt.year
    return df


def check_integrity(d1: pd.DataFrame, d5: pd.DataFrame) -> dict:
    """Validate the feed against the published README and our own assumptions."""
    out: dict = {}
    out["rows_1m"] = len(d1)
    out["rows_5m"] = len(d5)
    out["rows_1m_match_readme"] = len(d1) == EXPECTED_1M_ROWS
    out["rows_5m_match_readme"] = len(d5) == EXPECTED_5M_ROWS
    out["ts_1m_monotonic"] = bool(d1["ts"].is_monotonic_increasing)
    out["ts_5m_monotonic"] = bool(d5["ts"].is_monotonic_increasing)
    out["ts_1m_duplicates"] = int(d1["ts"].duplicated().sum())
    out["ts_5m_duplicates"] = int(d5["ts"].duplicated().sum())

    rth = d1[(d1["mins"] >= RTH_OPEN_MIN) & (d1["mins"] < RTH_CLOSE_MIN)]
    first = rth.groupby("date")["mins"].min()
    out["sessions_total"] = int(len(first))
    out["sessions_opening_0930"] = int((first == RTH_OPEN_MIN).sum())
    out["sessions_missing_0930"] = int((first != RTH_OPEN_MIN).sum())

    bars = d1.groupby(["year", "date"]).size().groupby(level=0).median()
    out["median_bars_per_day_by_year"] = bars.to_dict()
    return out


@dataclass
class Session:
    """One RTH session, as flat numpy arrays.

    Signals are computed on the 5-minute series (which carries EMA12/ATR14);
    stop and target fills are resolved on the 1-minute series, because a
    5-minute bar hides the intrabar path and would misprice tight stops.
    """

    date: pd.Timestamp
    year: int
    # 1-minute arrays
    m1_mins: np.ndarray
    m1_open: np.ndarray
    m1_high: np.ndarray
    m1_low: np.ndarray
    m1_close: np.ndarray
    m1_volume: np.ndarray
    # 5-minute arrays
    m5_mins: np.ndarray
    m5_open: np.ndarray
    m5_high: np.ndarray
    m5_low: np.ndarray
    m5_close: np.ndarray
    m5_ema12: np.ndarray
    m5_atr14: np.ndarray
    m5_emas: dict = field(default_factory=dict)   # period -> array
    # previous session context
    prev_close: float = float("nan")
    prev_high: float = float("nan")
    prev_low: float = float("nan")
    # Cross-session context, computed from PRIOR sessions only.
    ctx: dict = field(default_factory=dict)

    @property
    def n_bars(self) -> int:
        return len(self.m1_mins)

    def m5_bar_at(self, minute: int) -> int | None:
        """Index of the 5-minute bar that *starts* at ``minute``, or None."""
        idx = np.flatnonzero(self.m5_mins == minute)
        return int(idx[0]) if len(idx) else None

    def m1_index_at_or_after(self, minute: int) -> int | None:
        idx = np.flatnonzero(self.m1_mins >= minute)
        return int(idx[0]) if len(idx) else None


def build_sessions(d1: pd.DataFrame, d5: pd.DataFrame, cfg: DataConfig | None = None
                   ) -> list[Session]:
    """Slice the feed into per-day :class:`Session` objects, RTH only."""
    cfg = cfg or DataConfig()
    degraded = {pd.Timestamp(d).date() for d in cfg.degraded_days}

    r1 = d1[(d1["mins"] >= RTH_OPEN_MIN) & (d1["mins"] < RTH_CLOSE_MIN)]
    r5 = d5[(d5["mins"] >= RTH_OPEN_MIN) & (d5["mins"] < RTH_CLOSE_MIN)]
    r1 = r1[(r1["year"] >= cfg.start_year) & (r1["year"] <= cfg.end_year)]
    r5 = r5[(r5["year"] >= cfg.start_year) & (r5["year"] <= cfg.end_year)]

    # Previous-session context comes from the full RTH history, so that the
    # first day of the window still has a valid prior day.
    full_rth = d1[(d1["mins"] >= RTH_OPEN_MIN) & (d1["mins"] < RTH_CLOSE_MIN)]
    daily = full_rth.groupby("date").agg(close=("close", "last"),
                                         high=("high", "max"),
                                         low=("low", "min"))
    prev = daily.shift(1)

    g5 = {d: g for d, g in r5.groupby("date")}
    sessions: list[Session] = []
    for d, g1 in r1.groupby("date"):
        if cfg.exclude_degraded and d.date() in degraded:
            continue
        g5d = g5.get(d)
        if g5d is None or len(g5d) == 0:
            continue
        g1 = g1.sort_values("mins")
        g5d = g5d.sort_values("mins")
        p = prev.loc[d] if d in prev.index else None
        sessions.append(Session(
            date=d, year=int(d.year),
            m1_mins=g1["mins"].to_numpy(), m1_open=g1["open"].to_numpy(),
            m1_high=g1["high"].to_numpy(), m1_low=g1["low"].to_numpy(),
            m1_close=g1["close"].to_numpy(), m1_volume=g1["volume"].to_numpy(),
            m5_mins=g5d["mins"].to_numpy(), m5_open=g5d["open"].to_numpy(),
            m5_high=g5d["high"].to_numpy(), m5_low=g5d["low"].to_numpy(),
            m5_close=g5d["close"].to_numpy(),
            m5_ema12=g5d["ema12"].to_numpy(), m5_atr14=g5d["atr14"].to_numpy(),
            m5_emas={p: g5d[f"ema{p}"].to_numpy() for p in EMA_PERIODS
                     if f"ema{p}" in g5d.columns},
            prev_close=float(p["close"]) if p is not None and pd.notna(p["close"]) else float("nan"),
            prev_high=float(p["high"]) if p is not None and pd.notna(p["high"]) else float("nan"),
            prev_low=float(p["low"]) if p is not None and pd.notna(p["low"]) else float("nan"),
        ))
    _attach_context(sessions)
    return sessions


def _attach_context(sessions: list[Session], lookback: int = 60) -> None:
    """Attach volatility context derived only from earlier sessions.

    ``atr_ratio`` compares today's opening ATR14 against the trailing median of
    the previous ``lookback`` sessions. The median is shifted, so a session
    never sees its own value -- filters built on this cannot peek ahead.
    """
    opens = []
    for s in sessions:
        i = s.m5_bar_at(RTH_OPEN_MIN)
        opens.append(float(s.m5_atr14[i]) if i is not None else float("nan"))
    arr = pd.Series(opens, dtype=float)
    trailing = arr.shift(1).rolling(lookback, min_periods=20).median()
    for s, a, m in zip(sessions, arr, trailing):
        s.ctx["atr_open"] = float(a)
        s.ctx["atr_median"] = float(m) if pd.notna(m) else float("nan")
        s.ctx["atr_ratio"] = float(a / m) if pd.notna(m) and m > 0 else float("nan")


@lru_cache(maxsize=4)
def load_sessions(start_year: int = 2016, end_year: int = 2026,
                  exclude_degraded: bool = False) -> list[Session]:
    """Convenience loader with memoisation -- building sessions is slow."""
    d1, d5 = load_raw()
    cfg = DataConfig(start_year=start_year, end_year=end_year,
                     exclude_degraded=exclude_degraded)
    return build_sessions(d1, d5, cfg)


# --- derived indicators -----------------------------------------------------
# The shipped 5-minute file carries EMA12 and ATR14 only. Searching over other
# EMA lengths means computing them ourselves -- and they must be computed on
# the 24-hour continuous series, not on RTH bars alone. An RTH-only EMA is a
# different number and would silently produce different signals.

def ema_sma_seeded(values: np.ndarray, period: int) -> np.ndarray:
    """EMA with alpha = 2/(period+1), seeded with the SMA of the first
    ``period`` observations. The first ``period - 1`` entries are NaN.

    This mirrors the convention used by the data provider for ``ema12``, which
    lets us validate the implementation against their column.
    """
    n = len(values)
    out = np.full(n, np.nan)
    if n < period:
        return out
    alpha = 2.0 / (period + 1.0)
    out[period - 1] = values[:period].mean()
    for i in range(period, n):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def add_emas(d5: pd.DataFrame, periods: tuple[int, ...] = (8, 12, 21, 50)
             ) -> pd.DataFrame:
    """Attach ``ema{p}`` columns computed over the full 24-hour 5m series."""
    close = d5["close"].to_numpy(dtype=float)
    for p in periods:
        d5[f"ema{p}"] = ema_sma_seeded(close, p)
    return d5


def validate_ema_reimplementation(d5: pd.DataFrame, tol: float = 1e-6) -> dict:
    """Compare our recomputed EMA12 against the provider's ``ema12`` column."""
    if "ema12_check" not in d5.columns:
        d5 = d5.copy()
        d5["ema12_check"] = ema_sma_seeded(d5["close"].to_numpy(dtype=float), 12)
    both = d5[["ema12", "ema12_check"]].dropna()
    diff = (both["ema12"] - both["ema12_check"]).abs()
    return {
        "compared": int(len(both)),
        "max_abs_diff": float(diff.max()) if len(both) else float("nan"),
        "matches": bool(len(both) and diff.max() < tol),
    }


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Wilder's true range. The first bar has no previous close, so it falls
    back to the bar's own range."""
    n = len(high)
    tr = np.empty(n)
    if n == 0:
        return tr
    tr[0] = high[0] - low[0]
    if n > 1:
        prev = close[:-1]
        tr[1:] = np.maximum.reduce([
            high[1:] - low[1:],
            np.abs(high[1:] - prev),
            np.abs(low[1:] - prev),
        ])
    return tr


def atr_wilder_sma_seeded(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                          period: int = 14) -> np.ndarray:
    """Wilder ATR with alpha = 1/period, seeded with the SMA of the first
    ``period`` true ranges. The first ``period - 1`` entries are NaN.

    The backtest read ``atr14`` straight out of the data file and never
    computed it. Live trading has to compute it, so this exists -- and is
    checked against the provider's column by
    :func:`validate_atr_reimplementation`, the same way the EMA is.
    """
    n = len(high)
    out = np.full(n, np.nan)
    if n < period:
        return out
    tr = true_range(high, low, close)
    out[period - 1] = tr[:period].mean()
    for i in range(period, n):
        out[i] = (out[i - 1] * (period - 1) + tr[i]) / period
    return out


def validate_atr_reimplementation(d5: pd.DataFrame, tol: float = 1e-6) -> dict:
    """Compare our recomputed ATR14 against the provider's ``atr14`` column."""
    ours = atr_wilder_sma_seeded(
        d5["high"].to_numpy(dtype=float),
        d5["low"].to_numpy(dtype=float),
        d5["close"].to_numpy(dtype=float),
        14,
    )
    both = pd.DataFrame({"theirs": d5["atr14"].to_numpy(dtype=float), "ours": ours}).dropna()
    diff = (both["theirs"] - both["ours"]).abs()
    return {
        "compared": int(len(both)),
        "max_abs_diff": float(diff.max()) if len(both) else float("nan"),
        "matches": bool(len(both) and diff.max() < tol),
    }
