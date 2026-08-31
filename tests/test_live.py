"""Tests for the live execution layer.

The guardrail tests are the important ones: every gate must refuse, not warn.
A guardrail that can be talked out of its refusal is decoration.
"""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from live.guardrails import (Decision, GuardrailConfig, consistency_advice,
                             evaluate, MIN_SESSION_BARS)
from live.runner import stop_ticks
from live.state import AccountState, DayRecord
from live.topstepx import (OrderSide, OrderType, TopstepXClient, TopstepXConfig,
                           TopstepXError)
from orb.config import TOPSTEP_50K
from orb.propfirm import trail_floor

ET = ZoneInfo("America/New_York")
DECISION_MINUTE = 9 * 60 + 34          # 09:34 ET, close of the 09:30 5m bar


def at(hh, mm, day="2026-06-10"):
    y, m, d = (int(x) for x in day.split("-"))
    return datetime(y, m, d, hh, mm, tzinfo=ET)


@pytest.fixture
def state(tmp_path):
    return AccountState.load(tmp_path / "state.json", TOPSTEP_50K)


@pytest.fixture
def cfg():
    return GuardrailConfig()


def ev(state, cfg, tmp_path, **over):
    kw = dict(requested_size=2, stop_points=15.0, now_et=at(9, 34),
              decision_minute=DECISION_MINUTE, session_bars=276,
              clock_skew_seconds=0.0, open_positions=0,
              kill_switch_dir=tmp_path)
    kw.update(over)
    return evaluate(state, cfg, TOPSTEP_50K, **kw)


# --- the happy path ------------------------------------------------------
def test_a_normal_signal_is_allowed(state, cfg, tmp_path):
    d = ev(state, cfg, tmp_path)
    assert d.allowed and d.size == 2


# --- gates that must refuse ----------------------------------------------
def test_kill_switch_stops_everything(state, cfg, tmp_path):
    (tmp_path / "STOP").write_text("")
    assert not ev(state, cfg, tmp_path).allowed


def test_existing_position_blocks_a_second_entry(state, cfg, tmp_path):
    d = ev(state, cfg, tmp_path, open_positions=1)
    assert not d.allowed and "already open" in d.reasons[0]


def test_one_trade_per_day(state, cfg, tmp_path):
    state.record_day(DayRecord("2026-06-10", 120.0, 2, 1, 20000, 20050, "time"))
    d = ev(state, cfg, tmp_path)
    assert not d.allowed and "already traded" in d.reasons[0]


def test_clock_skew_refuses(state, cfg, tmp_path):
    assert not ev(state, cfg, tmp_path, clock_skew_seconds=120).allowed


def test_too_early_and_too_late_both_refuse(state, cfg, tmp_path):
    assert not ev(state, cfg, tmp_path, now_et=at(9, 31)).allowed
    assert not ev(state, cfg, tmp_path, now_et=at(10, 30)).allowed


def test_regular_hours_only_feed_refuses(state, cfg, tmp_path):
    """An RTH-only feed produces a different EMA and therefore a different
    signal, with no error anywhere. Refusing is the only safe response."""
    d = ev(state, cfg, tmp_path, session_bars=78)
    assert not d.allowed and "regular-hours" in d.reasons[0]
    assert ev(state, cfg, tmp_path, session_bars=MIN_SESSION_BARS + 1).allowed


def test_non_positive_stop_refuses(state, cfg, tmp_path):
    assert not ev(state, cfg, tmp_path, stop_points=0).allowed


# --- sizing against the remaining buffer ---------------------------------
def test_size_is_capped_by_the_drawdown_buffer(state, cfg, tmp_path):
    """With the floor nearly reached, the bot must shrink or stand aside even
    though the signal itself is fine."""
    state.cum_closed = -1_650.0          # buffer is now $350
    d = ev(state, cfg, tmp_path, requested_size=10)
    assert not d.allowed or d.size < 10


def test_no_affordable_size_refuses(state, cfg, tmp_path):
    state.cum_closed = -1_800.0          # $200 buffer, inside the safety margin
    d = ev(state, cfg, tmp_path)
    assert not d.allowed


def test_size_never_exceeds_the_micro_cap(state, cfg, tmp_path):
    state.cum_closed = 50_000.0          # huge buffer
    d = ev(state, cfg, tmp_path, requested_size=999)
    assert d.size <= TOPSTEP_50K.max_contracts_micro


def test_daily_loss_limit_caps_size(state, cfg, tmp_path):
    state.cum_closed = 50_000.0
    d = ev(state, cfg, tmp_path, requested_size=999, stop_points=15.0)
    # $1000 limit less $200 margin, over ~$31.2 risk per micro
    assert d.size <= 26


# --- consistency ---------------------------------------------------------
def test_consistency_advice_fires_on_a_dominant_day(state, cfg):
    state.cum_closed = 500.0
    msg = consistency_advice(state, TOPSTEP_50K, projected_win=2_600.0)
    assert msg and "best-day share" in msg


def test_consistency_advice_silent_when_balanced(state, cfg):
    state.cum_closed = 5_000.0
    state.best_day = 400.0
    assert consistency_advice(state, TOPSTEP_50K, projected_win=300.0) is None


# --- state ---------------------------------------------------------------
def test_floor_trails_up_and_locks_at_start_balance(state):
    for i, pnl in enumerate([800.0, 800.0, 800.0, 800.0]):
        state.record_day(DayRecord(f"2026-06-{10+i:02d}", pnl, 2, 1, 1, 1, "time"))
    assert state.peak == pytest.approx(3_200.0)
    assert state.mll_floor == pytest.approx(0.0)     # locked, not 1200


def test_state_survives_a_restart(tmp_path):
    p = tmp_path / "s.json"
    a = AccountState.load(p, TOPSTEP_50K)
    a.record_day(DayRecord("2026-06-10", 250.0, 2, 1, 1, 1, "time"))
    b = AccountState.load(p, TOPSTEP_50K)
    assert b.cum_closed == pytest.approx(250.0)
    assert b.mll_floor == a.mll_floor and b.winning_days == a.winning_days


def test_duplicate_day_is_ignored(state):
    r = DayRecord("2026-06-10", 250.0, 2, 1, 1, 1, "time")
    state.record_day(r)
    state.record_day(r)
    assert state.trade_days == 1


def test_live_and_backtest_share_one_floor_rule():
    """The bot and the simulator must not disagree about where the floor is."""
    assert trail_floor(-2000.0, 1500.0, TOPSTEP_50K) == pytest.approx(-500.0)
    assert trail_floor(-500.0, 5000.0, TOPSTEP_50K) == pytest.approx(0.0)
    assert trail_floor(-500.0, 100.0, TOPSTEP_50K) == pytest.approx(-500.0)


# --- order plumbing ------------------------------------------------------
@pytest.mark.parametrize("points,tick,expected", [
    (15.0, 0.25, 60), (15.1, 0.25, 61), (0.25, 0.25, 1), (0.1, 0.25, 1),
])
def test_stop_ticks_rounds_up(points, tick, expected):
    """Rounding down would place the stop tighter than the strategy specifies."""
    assert stop_ticks(points, tick) == expected


class _FakeResponse:
    def __init__(self, payload, status=200):
        self._p, self.status_code, self.text = payload, status, str(payload)

    def json(self):
        return self._p


class _FakeSession:
    def __init__(self, payload):
        self.payload, self.calls = payload, []

    def post(self, url, headers=None, data=None, timeout=None):
        import json as _json
        self.calls.append((url, _json.loads(data), headers))
        return _FakeResponse(self.payload)


def test_place_order_body_shape():
    fake = _FakeSession({"success": True, "orderId": 1, "token": "t"})
    c = TopstepXClient(TopstepXConfig("u", "k"), session=fake)
    c._token, c._token_at = "tok", 9e18       # skip auth
    c.place_order(465, "CON.F.US.MNQ.U26", OrderSide.BUY, 2,
                  order_type=OrderType.MARKET, stop_loss_ticks=60, custom_tag="x")
    url, body, headers = fake.calls[-1]
    assert url.endswith("/api/Order/place")
    assert body["accountId"] == 465 and body["size"] == 2
    assert body["type"] == 2 and body["side"] == 0
    assert body["stopLossBracket"] == {"ticks": 60, "type": 4}
    assert headers["Authorization"] == "Bearer tok"


def test_place_order_rejects_a_non_positive_bracket():
    c = TopstepXClient(TopstepXConfig("u", "k"), session=_FakeSession({"success": True}))
    c._token, c._token_at = "tok", 9e18
    with pytest.raises(ValueError):
        c.place_order(1, "C", OrderSide.BUY, 1, stop_loss_ticks=0)


def test_api_failure_flag_raises():
    fake = _FakeSession({"success": False, "errorCode": 3, "errorMessage": "nope"})
    c = TopstepXClient(TopstepXConfig("u", "k"), session=fake)
    c._token, c._token_at = "tok", 9e18
    with pytest.raises(TopstepXError):
        c.open_positions(1)


def test_config_requires_credentials():
    with pytest.raises(ValueError):
        TopstepXConfig("", "")


def test_api_key_is_not_in_the_repr():
    cfg = TopstepXConfig("user", "SECRET-KEY-VALUE")
    assert "SECRET-KEY-VALUE" not in repr(cfg)
