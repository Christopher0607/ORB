"""Data-integrity and end-to-end regression tests.

These need the real Databento export, so they skip when it is absent. The
regression anchors pin the engine to figures produced by an independently
written prototype during the design phase -- if a refactor moves them, that is
a bug until proven otherwise.
"""
import pytest

pytest.importorskip("pandas")

from orb.config import CostModel  # noqa: E402
from orb.data import (EXPECTED_1M_ROWS, EXPECTED_5M_ROWS, atr_wilder_sma_seeded,  # noqa: E402
                      check_integrity, ema_sma_seeded, load_raw, load_sessions,
                      true_range, validate_atr_reimplementation,
                      validate_ema_reimplementation)
from orb.engine import run_backtest, trades_frame  # noqa: E402
from orb.strategies import build  # noqa: E402


def _have_data() -> bool:
    try:
        load_raw()
        return True
    except Exception:
        return False


real_data = pytest.mark.skipif(not _have_data(), reason="Databento export unavailable")


@real_data
def test_row_counts_match_the_published_readme():
    d1, d5 = load_raw()
    rep = check_integrity(d1, d5)
    assert rep["rows_1m"] == EXPECTED_1M_ROWS
    assert rep["rows_5m"] == EXPECTED_5M_ROWS


@real_data
def test_timestamps_are_strictly_ordered_and_unique():
    d1, d5 = load_raw()
    rep = check_integrity(d1, d5)
    assert rep["ts_1m_monotonic"] and rep["ts_5m_monotonic"]
    assert rep["ts_1m_duplicates"] == 0 and rep["ts_5m_duplicates"] == 0


@real_data
def test_every_session_has_an_0930_bar():
    """The strategies key off the New York open, so a missing opening bar would
    silently shift signals onto a different bar."""
    d1, d5 = load_raw()
    rep = check_integrity(d1, d5)
    assert rep["sessions_missing_0930"] == 0


@real_data
def test_our_ema_matches_the_providers_column():
    """Validates the EMA convention (SMA-seeded, alpha = 2/(n+1)) against the
    shipped ema12, which licenses the derived ema8/21/50 columns."""
    _, d5 = load_raw()
    rep = validate_ema_reimplementation(d5)
    assert rep["matches"], rep


def test_ema_is_sma_seeded_and_leaves_a_nan_prefix():
    import numpy as np
    v = np.arange(1, 21, dtype=float)
    e = ema_sma_seeded(v, 12)
    assert np.isnan(e[:11]).all()
    assert e[11] == pytest.approx(v[:12].mean())
    alpha = 2 / 13
    assert e[12] == pytest.approx(alpha * v[12] + (1 - alpha) * e[11])


@real_data
@pytest.mark.parametrize("name,params,n,total,dd", [
    ("orb", dict(or_minutes=15, stop_mode="range_edge"), 2740, 8399, -8923),
    ("ema_open", dict(stop_atr=None, max_hold_minutes=360), 2748, 39821, -7275),
    ("ema_open", dict(stop_atr=1.0, max_hold_minutes=360), 2748, 22534, -2040),
])
def test_regression_anchors(name, params, n, total, dd):
    sessions = load_sessions(2016, 2026)
    res = run_backtest(sessions, build(name, **params), CostModel(), 1)
    tf = trades_frame(res)
    eq = tf["net_dollars"].cumsum()
    assert len(tf) == n
    assert tf["net_dollars"].sum() == pytest.approx(total, abs=1.0)
    assert (eq - eq.cummax()).min() == pytest.approx(dd, abs=1.0)


@real_data
def test_our_atr_matches_the_providers_column():
    """The backtest only ever read atr14 out of the data file. Live trading has
    to compute it, so the computation is pinned against the vendor's column --
    a wrong ATR means a wrong stop distance on every single trade."""
    _, d5 = load_raw()
    rep = validate_atr_reimplementation(d5)
    assert rep["matches"], rep
    assert rep["compared"] > 900_000


def test_true_range_handles_the_first_bar():
    """No previous close exists for bar zero, so it falls back to the range."""
    import numpy as np
    h = np.array([10.0, 12.0, 11.0])
    l = np.array([9.0, 10.5, 9.5])
    c = np.array([9.5, 11.0, 10.0])
    tr = true_range(h, l, c)
    assert tr[0] == pytest.approx(1.0)
    # bar 1: max(12-10.5, |12-9.5|, |10.5-9.5|) = 2.5
    assert tr[1] == pytest.approx(2.5)


def test_atr_is_sma_seeded_with_a_nan_prefix():
    import numpy as np
    rng = np.random.default_rng(0)
    c = 100 + np.cumsum(rng.normal(0, 1, 60))
    h, l = c + 1.0, c - 1.0
    a = atr_wilder_sma_seeded(h, l, c, 14)
    assert np.isnan(a[:13]).all()
    assert not np.isnan(a[13])
    tr = true_range(h, l, c)
    assert a[13] == pytest.approx(tr[:14].mean())
    # Wilder smoothing: alpha = 1/period
    assert a[14] == pytest.approx((a[13] * 13 + tr[14]) / 14)
