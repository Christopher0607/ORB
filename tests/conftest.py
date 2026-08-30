import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orb.config import RTH_OPEN_MIN  # noqa: E402
from orb.data import Session  # noqa: E402


def make_session(n_1m: int = 390, base: float = 20_000.0, drift: float = 0.0,
                 seed: int = 0, atr: float = 10.0, ema_offset: float = -5.0
                 ) -> Session:
    """A deterministic synthetic RTH session for unit tests."""
    rng = np.random.default_rng(seed)
    mins = np.arange(RTH_OPEN_MIN, RTH_OPEN_MIN + n_1m)
    steps = rng.normal(drift, 1.0, n_1m)
    close = base + np.cumsum(steps)
    high = close + np.abs(rng.normal(0, 0.5, n_1m))
    low = close - np.abs(rng.normal(0, 0.5, n_1m))
    open_ = np.concatenate([[base], close[:-1]])
    vol = np.full(n_1m, 100, dtype=np.uint64)

    n5 = n_1m // 5
    m5_mins = np.arange(RTH_OPEN_MIN, RTH_OPEN_MIN + n5 * 5, 5)
    m5_close = close[4::5][:n5]
    m5_open = open_[0::5][:n5]
    m5_high = np.array([high[i * 5:(i + 1) * 5].max() for i in range(n5)])
    m5_low = np.array([low[i * 5:(i + 1) * 5].min() for i in range(n5)])
    m5_ema = m5_close + ema_offset
    m5_atr = np.full(n5, atr)

    return Session(
        date="2024-01-02", year=2024,
        m1_mins=mins, m1_open=open_, m1_high=high, m1_low=low,
        m1_close=close, m1_volume=vol,
        m5_mins=m5_mins, m5_open=m5_open, m5_high=m5_high, m5_low=m5_low,
        m5_close=m5_close, m5_ema12=m5_ema, m5_atr14=m5_atr,
        m5_emas={12: m5_ema, 8: m5_ema, 21: m5_ema, 50: m5_ema},
        prev_close=base, prev_high=base + 20, prev_low=base - 20,
        ctx={"atr_open": atr, "atr_median": atr, "atr_ratio": 1.0},
    )


@pytest.fixture
def session():
    return make_session()
