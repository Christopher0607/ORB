"""The live loop: one trade per session, placed from this machine.

Shape of a day:

    09:35 ET  the 09:30 five-minute bar has closed -> compute the signal from
              the same code the backtest ran, run the guardrails, and if
              everything passes send a market order carrying a server-side
              protective stop
    ...       poll the position; the stop is held by Topstep, not by this loop,
              so a crash here leaves the position protected
    15:35 ET  flatten whatever is left and settle the day into account state

Modes: ``dry`` computes and logs everything but sends no orders (the default),
``live`` actually trades, ``replay`` drives the same signal path over history.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from orb.config import RTH_OPEN_MIN, PropFirmRules, TOPSTEP_50K
from orb.strategies import build
from .guardrails import Decision, GuardrailConfig, consistency_advice, evaluate
from .session_live import (add_indicators, bars_to_frame, build_live_session,
                           decorate, session_bar_count)
from .state import AccountState, DayRecord
from .topstepx import BarUnit, OrderSide, OrderType, TopstepXClient, TopstepXError

ET = ZoneInfo("America/New_York")
log = logging.getLogger(__name__)


@dataclass
class LiveConfig:
    account_id: int = 0
    contract_id: str = ""
    symbol_root: str = "MNQ"
    contracts: int = 2
    point_value: float = 2.0
    tick_size: float = 0.25
    # strategy parameters -- these are the walk-forward validated ones
    ema_period: int = 12
    signal_bar_minutes: int = 5
    direction_mode: str = "both"
    stop_atr: float = 1.0
    max_hold_minutes: int = 360
    # operations
    history_days: int = 12          # enough 24h history to seed EMA/ATR
    poll_seconds: float = 15.0
    state_path: str = "out/live_state.json"
    audit_path: str = "out/live_audit.jsonl"
    kill_switch_dir: str = "."
    guard: GuardrailConfig = field(default_factory=GuardrailConfig)
    rules: PropFirmRules = field(default_factory=lambda: TOPSTEP_50K)

    @property
    def exit_minute(self) -> int:
        return RTH_OPEN_MIN + self.signal_bar_minutes - 1 + self.max_hold_minutes

    @property
    def decision_minute(self) -> int:
        return RTH_OPEN_MIN + self.signal_bar_minutes - 1


class Audit:
    """Append-only JSONL record of every decision, so a surprising day can be
    reconstructed afterwards rather than argued about."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **fields) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        log.info("%s %s", event, {k: v for k, v in fields.items() if k != "bars"})


def fetch_history(client: TopstepXClient, cfg: LiveConfig,
                  end: datetime | None = None) -> pd.DataFrame:
    """Pull enough 24-hour 5-minute history to seed EMA and ATR."""
    end = end or datetime.now(timezone.utc)
    start = end - timedelta(days=cfg.history_days)
    bars = client.bars(cfg.contract_id, start, end, unit=BarUnit.MINUTE,
                       unit_number=cfg.signal_bar_minutes, include_partial=False)
    df = bars_to_frame(bars)
    if df.empty:
        raise TopstepXError("history request returned no bars")
    return add_indicators(decorate(df))


def compute_signal(m5: pd.DataFrame, trade_date, cfg: LiveConfig):
    """Run the backtested strategy over a live-built session.

    Returns ``(signal, session_bar_count)``. The strategy object and the
    session it consumes are the same ones the backtest used; nothing about the
    entry rule is reimplemented here.
    """
    strat = build("ema_open", ema_period=cfg.ema_period,
                  signal_bar_minutes=cfg.signal_bar_minutes,
                  direction_mode=cfg.direction_mode, stop_atr=cfg.stop_atr,
                  max_hold_minutes=cfg.max_hold_minutes)
    session = build_live_session(m5, trade_date)
    n_bars = session_bar_count(m5, trade_date)
    if session is None:
        return None, n_bars, strat
    from orb.engine import _masked_session
    sig = strat.generate(_masked_session(session, strat.decision_minute))
    return sig, n_bars, strat


def stop_ticks(stop_points: float, tick_size: float) -> int:
    """Convert a price distance into the bracket's tick count, rounding up so
    the stop is never tighter than intended."""
    import math
    return max(1, int(math.ceil(stop_points / tick_size - 1e-9)))


class Runner:
    def __init__(self, client: TopstepXClient, cfg: LiveConfig, *, live: bool = False):
        self.c = client
        self.cfg = cfg
        self.live = live
        self.state = AccountState.load(cfg.state_path, cfg.rules)
        self.audit = Audit(cfg.audit_path)

    # -- helpers ----------------------------------------------------------
    def now_et(self) -> datetime:
        return datetime.now(timezone.utc).astimezone(ET)

    def clock_skew(self) -> float:
        """Difference between our clock and the exchange feed's newest bar.

        A machine whose clock has drifted will act at the wrong minute, which
        for a rule defined at one bar of the day is fatal.
        """
        try:
            end = datetime.now(timezone.utc)
            bars = self.c.bars(self.cfg.contract_id, end - timedelta(hours=2), end,
                               unit=BarUnit.MINUTE, unit_number=1, limit=5,
                               include_partial=False)
            if not bars:
                return 0.0
            last = pd.Timestamp(bars[-1]["t"]).to_pydatetime()
            return (end - last).total_seconds() - 60.0
        except Exception as exc:              # never let diagnostics stop trading
            log.warning("clock check failed: %s", exc)
            return 0.0

    def reconcile(self) -> list[dict]:
        pos = self.c.open_positions(self.cfg.account_id)
        if pos:
            self.audit.write("startup_position_found", positions=pos)
            log.warning("account already holds %d position(s)", len(pos))
        return pos

    # -- the day ----------------------------------------------------------
    def run_once(self) -> Decision:
        now = self.now_et()
        m5 = fetch_history(self.c, self.cfg)
        sig, n_bars, strat = compute_signal(m5, pd.Timestamp(now.date()), self.cfg)

        if sig is None:
            d = Decision(allowed=False)
            d.refuse("no signal for today (missing 09:30 bar or flat close vs EMA)")
            self.audit.write("no_signal", bars=n_bars, date=str(now.date()))
            return d

        stop_points = abs(sig.entry_price - sig.stop_price)
        positions = self.reconcile()
        decision = evaluate(
            self.state, self.cfg.guard, self.cfg.rules,
            requested_size=self.cfg.contracts, stop_points=stop_points,
            now_et=now, decision_minute=self.cfg.decision_minute,
            session_bars=n_bars, clock_skew_seconds=self.clock_skew(),
            open_positions=len(positions), kill_switch_dir=self.cfg.kill_switch_dir)

        self.audit.write("signal",
                         direction=sig.direction, entry=sig.entry_price,
                         stop=sig.stop_price, stop_points=round(stop_points, 2),
                         atr=sig.meta.get("atr"), bars=n_bars,
                         decision=str(decision))

        if not decision.allowed:
            log.warning("standing down: %s", decision)
            return decision

        ticks = stop_ticks(stop_points, self.cfg.tick_size)
        side = OrderSide.BUY if sig.direction > 0 else OrderSide.SELL
        tag = f"emaopen-{now:%Y%m%d}"

        if not self.live:
            self.audit.write("dry_run_order", side=int(side), size=decision.size,
                             stop_ticks=ticks, tag=tag)
            log.info("DRY RUN would send: %s %d %s, stop %d ticks (%.2f pts)",
                     side.name, decision.size, self.cfg.contract_id, ticks, stop_points)
            return decision

        resp = self.c.place_order(
            self.cfg.account_id, self.cfg.contract_id, side, decision.size,
            order_type=OrderType.MARKET, stop_loss_ticks=ticks, custom_tag=tag)
        self.audit.write("order_placed", response=resp, side=int(side),
                         size=decision.size, stop_ticks=ticks)
        log.info("order sent: %s", resp)
        return decision

    def manage_until_exit(self) -> None:
        """Poll until flat or the time stop, then flatten and settle."""
        cfg = self.cfg
        while True:
            now = self.now_et()
            minute_of_day = now.hour * 60 + now.minute
            kill = Path(cfg.kill_switch_dir) / cfg.guard.kill_switch

            positions = [] if not self.live else self.c.open_positions(cfg.account_id)
            if self.live and not positions:
                self.audit.write("flat", at=str(now))
                return

            if kill.exists():
                self.audit.write("kill_switch_flatten", at=str(now))
                self.flatten("kill switch")
                return

            if minute_of_day >= cfg.exit_minute:
                self.audit.write("time_stop", at=str(now),
                                 exit_minute=cfg.exit_minute)
                self.flatten("time stop")
                return

            time.sleep(cfg.poll_seconds)

    def flatten(self, why: str) -> None:
        if not self.live:
            self.audit.write("dry_run_flatten", why=why)
            return
        for attempt in range(5):
            try:
                resp = self.c.close_position(self.cfg.account_id, self.cfg.contract_id)
                self.audit.write("flattened", why=why, response=resp, attempt=attempt)
                return
            except TopstepXError as exc:
                log.error("flatten attempt %d failed: %s", attempt, exc)
                time.sleep(2 ** attempt)
        # The server-side stop is still in place, which is why it is attached
        # at entry rather than managed from here.
        self.audit.write("flatten_failed", why=why,
                         note="server-side stop bracket remains active")
        log.critical("could not flatten; the protective stop is still on the "
                     "server, but close the position manually now")

    def settle(self, realized: float, direction: int, entry: float, exit_px: float,
               reason: str) -> None:
        rec = DayRecord(date=self.now_et().date().isoformat(), realized=realized,
                        contracts=self.cfg.contracts, direction=direction,
                        entry=entry, exit=exit_px, reason=reason)
        self.state.record_day(rec, self.cfg.rules)
        self.audit.write("settled", **rec.__dict__)
        advice = consistency_advice(self.state, self.cfg.rules, 0.0)
        if advice:
            log.warning("consistency: %s", advice)
        log.info("account: %s", self.state.summary(self.cfg.rules))
