"""Persistent account state.

The trailing drawdown is path-dependent, so the bot cannot work out where its
floor sits from today's data alone -- it has to remember. This is that memory,
written to disk after every change so a restart mid-session picks up where it
left off rather than starting from a clean, and wrong, slate.
"""
from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from orb.config import PropFirmRules, TOPSTEP_50K
from orb.propfirm import trail_floor

log = logging.getLogger(__name__)


@dataclass
class DayRecord:
    date: str
    realized: float
    contracts: int
    direction: int
    entry: float
    exit: float
    reason: str


@dataclass
class AccountState:
    """Everything needed to evaluate the Topstep rules going forward."""

    account_id: int = 0
    cum_closed: float = 0.0      # realised profit since tracking began
    peak: float = 0.0            # high-water mark of the closed balance
    mll_floor: float = -2_000.0  # absolute equity floor, trails upward
    best_day: float = 0.0
    winning_days: int = 0
    trade_days: int = 0
    last_trade_date: str = ""
    days: list = field(default_factory=list)
    path: str = ""

    # -- persistence ------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path, rules: PropFirmRules = TOPSTEP_50K) -> "AccountState":
        p = Path(path)
        if not p.exists():
            st = cls(mll_floor=-rules.max_loss_limit, path=str(p))
            st.save()
            log.info("new account state at %s", p)
            return st
        data = json.loads(p.read_text())
        data["path"] = str(p)
        data.pop("_comment", None)
        return cls(**data)

    def save(self) -> None:
        if not self.path:
            return
        p = Path(self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload.pop("path", None)
        # Atomic write: a half-written state file would misplace the floor.
        with tempfile.NamedTemporaryFile("w", dir=p.parent, delete=False,
                                         encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            tmp = fh.name
        Path(tmp).replace(p)

    # -- rule state -------------------------------------------------------
    def record_day(self, rec: DayRecord, rules: PropFirmRules = TOPSTEP_50K) -> None:
        """Settle one trading day and advance the trailing floor."""
        if any(d.get("date") == rec.date for d in self.days):
            log.warning("day %s already recorded; ignoring duplicate", rec.date)
            return
        self.cum_closed += rec.realized
        self.best_day = max(self.best_day, rec.realized)
        self.trade_days += 1
        if rec.realized >= rules.min_winning_day_amount:
            self.winning_days += 1
        self.peak = max(self.peak, self.cum_closed)
        self.mll_floor = trail_floor(self.mll_floor, self.peak, rules)
        self.last_trade_date = rec.date
        self.days.append(asdict(rec))
        self.save()

    def buffer(self, open_pnl: float = 0.0) -> float:
        """Dollars of room between current equity and the floor."""
        return (self.cum_closed + open_pnl) - self.mll_floor

    def consistency_ratio(self, pending: float = 0.0) -> float:
        total = self.cum_closed + pending
        best = max(self.best_day, pending)
        return best / total if total > 0 else float("inf")

    def progress(self, rules: PropFirmRules = TOPSTEP_50K) -> float:
        return self.cum_closed / rules.profit_target if rules.profit_target else 0.0

    def traded_on(self, date_str: str) -> bool:
        return any(d.get("date") == date_str for d in self.days)

    def summary(self, rules: PropFirmRules = TOPSTEP_50K) -> str:
        return (f"balance ${self.cum_closed:,.0f} | peak ${self.peak:,.0f} | "
                f"floor ${self.mll_floor:,.0f} | buffer ${self.buffer():,.0f} | "
                f"best day ${self.best_day:,.0f} | "
                f"consistency {self.consistency_ratio():.0%} | "
                f"winning days {self.winning_days}/{self.trade_days} | "
                f"target {self.progress(rules):.0%}")
