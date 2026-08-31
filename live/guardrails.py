"""Hard pre-trade gates.

The research behind this strategy found that the account does not die on a bad
trade -- the worst single-day loss at 2 micros is about $60 against a $1,000
daily limit -- it dies on a run of them eating the trailing drawdown. So the
gate that matters is not "is this trade good" but "can the account survive this
trade being wrong", measured against the remaining buffer rather than against a
fixed risk budget.

Every check returns a refusal, not a warning. A guardrail that can be overridden
by the thing it guards is decoration.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from orb.config import PropFirmRules, TOPSTEP_50K
from .state import AccountState

log = logging.getLogger(__name__)

# A full electronic session is ~276 five-minute bars; regular hours alone is
# ~78. Anything below this means the feed is RTH-only and the EMA is wrong.
MIN_SESSION_BARS = 150


@dataclass
class Decision:
    allowed: bool
    size: int = 0
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def refuse(self, why: str) -> "Decision":
        self.allowed = False
        self.size = 0
        self.reasons.append(why)
        return self

    def __str__(self) -> str:
        head = f"ALLOW {self.size}" if self.allowed else "REFUSE"
        detail = "; ".join(self.reasons or self.notes) or "no notes"
        return f"{head} :: {detail}"


@dataclass
class GuardrailConfig:
    point_value: float = 2.0            # MNQ
    cost_per_contract_rt: float = 1.20
    mll_safety_margin: float = 300.0    # dollars of floor we refuse to spend
    dll_safety_margin: float = 200.0
    max_clock_skew_seconds: float = 30.0
    signal_window_minutes: int = 3      # how late after 09:35 ET we still act
    kill_switch: str = "STOP"


def evaluate(state: AccountState, cfg: GuardrailConfig, rules: PropFirmRules,
             *, requested_size: int, stop_points: float, now_et: datetime,
             decision_minute: int, session_bars: int,
             clock_skew_seconds: float = 0.0,
             open_positions: int = 0,
             kill_switch_dir: str | Path = ".") -> Decision:
    """Decide whether -- and at what size -- to send today's order."""
    d = Decision(allowed=True, size=int(requested_size))

    # --- things that stop trading outright -------------------------------
    ks = Path(kill_switch_dir) / cfg.kill_switch
    if ks.exists():
        return d.refuse(f"kill switch present ({ks})")

    if open_positions:
        return d.refuse(f"{open_positions} position(s) already open; refusing to stack")

    date_str = now_et.date().isoformat()
    if state.traded_on(date_str):
        return d.refuse(f"already traded on {date_str}")

    if abs(clock_skew_seconds) > cfg.max_clock_skew_seconds:
        return d.refuse(f"clock skew {clock_skew_seconds:.1f}s exceeds "
                        f"{cfg.max_clock_skew_seconds:.0f}s")

    # The signal is defined at one minute of the day. Acting late means acting
    # on a different price than the one the rule specifies.
    minute_of_day = now_et.hour * 60 + now_et.minute
    entry_minute = decision_minute          # engine fills at the decision bar's close
    if minute_of_day < entry_minute:
        return d.refuse(f"too early: {now_et:%H:%M} ET, signal at {_hhmm(entry_minute)}")
    if minute_of_day > entry_minute + cfg.signal_window_minutes:
        return d.refuse(f"too late: {now_et:%H:%M} ET, window closed at "
                        f"{_hhmm(entry_minute + cfg.signal_window_minutes)}")

    # An RTH-only feed produces a different EMA and therefore a different
    # signal, without any error. Refuse rather than trade the wrong rule.
    if session_bars < MIN_SESSION_BARS:
        return d.refuse(f"feed returned {session_bars} bars for the session; "
                        f"expected >{MIN_SESSION_BARS} (looks regular-hours only)")

    if stop_points <= 0:
        return d.refuse(f"non-positive stop distance ({stop_points})")

    # --- sizing against what the account can actually survive -------------
    risk_per_contract = stop_points * cfg.point_value + cfg.cost_per_contract_rt

    buffer = state.buffer()
    spendable = buffer - cfg.mll_safety_margin
    if spendable <= 0:
        return d.refuse(f"drawdown buffer ${buffer:,.0f} is inside the "
                        f"${cfg.mll_safety_margin:,.0f} safety margin")
    max_by_mll = int(spendable // risk_per_contract)

    max_by_dll = 10 ** 6
    if rules.rta_enabled and rules.daily_loss_limit:
        dll_spendable = rules.daily_loss_limit - cfg.dll_safety_margin
        max_by_dll = int(dll_spendable // risk_per_contract) if dll_spendable > 0 else 0

    max_by_cap = rules.max_contracts_micro

    size = min(d.size, max_by_mll, max_by_dll, max_by_cap)
    if size < d.size:
        d.notes.append(
            f"size {d.size} -> {size} (mll {max_by_mll}, dll {max_by_dll}, cap {max_by_cap})")
    if size < 1:
        return d.refuse(
            f"no affordable size: risk ${risk_per_contract:,.2f}/contract vs "
            f"buffer ${buffer:,.0f}")

    d.size = size
    d.notes.append(f"risk ${risk_per_contract * size:,.0f} of ${buffer:,.0f} buffer")
    return d


def consistency_advice(state: AccountState, rules: PropFirmRules,
                       projected_win: float) -> str | None:
    """Warn when a winning day would push the best-day share past the limit.

    Not a refusal: a winning day is never rejected. But the 50% rule is what
    blocks roughly a fifth of otherwise-passing runs, so it is worth saying out
    loud before it happens.
    """
    total = state.cum_closed + projected_win
    best = max(state.best_day, projected_win)
    if total <= 0:
        return None
    ratio = best / total
    if ratio > rules.consistency_pct:
        needed = best / rules.consistency_pct
        return (f"a ${projected_win:,.0f} day would put the best-day share at "
                f"{ratio:.0%} (limit {rules.consistency_pct:.0%}); total profit "
                f"would need to reach ${needed:,.0f} before payout")
    return None


def _hhmm(minute_of_day: int) -> str:
    return f"{minute_of_day // 60:02d}:{minute_of_day % 60:02d}"
