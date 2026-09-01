"""Configuration objects shared by every strategy, the engine and the rule engine.

Everything that could plausibly change -- contract multipliers, commissions,
prop-firm rules -- lives here as data rather than being hard-coded, because
prop firms revise their rules and we want to re-run rather than re-write.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

# --- market constants -------------------------------------------------------
TICK = 0.25                 # NQ/MNQ minimum price increment, index points
NQ_POINT_VALUE = 20.0       # $ per index point, E-mini NQ
MNQ_POINT_VALUE = 2.0       # $ per index point, Micro E-mini MNQ

RTH_OPEN_MIN = 9 * 60 + 30  # 09:30 America/New_York, minutes past midnight
RTH_CLOSE_MIN = 16 * 60     # 16:00 America/New_York


@dataclass(frozen=True)
class CostModel:
    """Round-turn transaction costs.

    ``slippage_ticks`` is charged *per side*. Stop-loss exits get an extra
    penalty because a resting stop becomes a market order and, in a fast
    market, fills worse than a limit would. This matters a great deal for
    configurations that exit on stops most of the time.
    """

    point_value: float = MNQ_POINT_VALUE
    commission_per_rt: float = 1.20      # $ per contract, round turn
    slippage_ticks: float = 1.0          # per side, in ticks
    stop_extra_slippage_ticks: float = 0.0   # additional, stop-exit side only

    def entry_slippage_points(self) -> float:
        return self.slippage_ticks * TICK

    def exit_slippage_points(self, is_stop: bool) -> float:
        t = self.slippage_ticks + (self.stop_extra_slippage_ticks if is_stop else 0.0)
        return t * TICK

    def cost_dollars(self, contracts: float, is_stop_exit: bool) -> float:
        """Total $ cost of one round turn of ``contracts`` contracts."""
        slip_pts = self.entry_slippage_points() + self.exit_slippage_points(is_stop_exit)
        return contracts * (slip_pts * self.point_value + self.commission_per_rt)

    # Entry and exit are costed separately so a position can be closed in
    # pieces. Both commission and slippage here are per contract, so splitting
    # an exit into legs costs the same in total as closing it at once -- the
    # legs' sizes still sum to the position. Only the stop-exit slippage
    # penalty differs between legs.
    def entry_cost_dollars(self, contracts: float) -> float:
        return contracts * (self.entry_slippage_points() * self.point_value
                            + self.commission_per_rt / 2.0)

    def exit_cost_dollars(self, contracts: float, is_stop_exit: bool) -> float:
        return contracts * (self.exit_slippage_points(is_stop_exit) * self.point_value
                            + self.commission_per_rt / 2.0)


@dataclass(frozen=True)
class PropFirmRules:
    """Topstep 50K Combine.

    Numbers below are transcribed from the user's screenshots of the Topstep
    dashboard. The two purchase options (Standard / No Activation Fee) have
    IDENTICAL trading rules -- they differ only in fees, which live in
    :class:`FeeSchedule`.

    ``trailing_basis`` is the one rule the screenshots do not disclose, so both
    variants are modelled and reported side by side:

    ``eod_closed``
        The max-loss limit trails the high-water mark of the *end-of-day closed
        balance*. Intraday open profit does not raise it.
    ``intraday_unrealized``
        The limit trails the high-water mark of *open equity*, tick by tick.
        Strictly harsher: an intraday spike you give back can end the account.
    """

    name: str = "Topstep 50K Combine"
    account_size: float = 50_000.0
    profit_target: float = 3_000.0
    max_loss_limit: float = 2_000.0
    consistency_pct: float = 0.50        # best day must be <= 50% of total profit
    max_contracts_mini: int = 5
    max_contracts_micro: int = 50

    # Responsible Trading Advantage: adds a daily loss limit but doubles
    # payout caps. Whether that trade is worth it is an empirical question.
    rta_enabled: bool = True
    daily_loss_limit: float | None = 1_000.0

    trailing_basis: Literal["eod_closed", "intraday_unrealized"] = "eod_closed"
    mll_locks_at_start_balance: bool = True

    # Topstep requires a minimum number of profitable days before payout.
    min_winning_days: int = 2
    min_winning_day_amount: float = 200.0

    def with_rta(self, enabled: bool) -> "PropFirmRules":
        return replace(self, rta_enabled=enabled,
                       daily_loss_limit=1_000.0 if enabled else None)

    def with_trailing(self, basis: str) -> "PropFirmRules":
        return replace(self, trailing_basis=basis)  # type: ignore[arg-type]


@dataclass(frozen=True)
class FeeSchedule:
    """The two Topstep 50K purchase options. Trading rules are identical."""

    label: str
    monthly: float
    reset: float
    activation: float
    # Each monthly rebill includes one reset credit.
    free_resets_per_month: int = 1

    def total_cost(self, months: int, paid_resets: int, activate: bool = True) -> float:
        return (self.monthly * months + self.reset * max(0, paid_resets)
                + (self.activation if activate else 0.0))


STANDARD = FeeSchedule(label="Standard", monthly=49.0, reset=49.0, activation=149.0)
NO_ACTIVATION_FEE = FeeSchedule(label="No Activation Fee", monthly=85.0,
                                reset=85.0, activation=0.0)

TOPSTEP_50K = PropFirmRules()


@dataclass(frozen=True)
class DataConfig:
    """Which slice of history to use.

    2010-2012 is excluded by default: those years carry only 113-282 one-minute
    bars per session against a full 1,380, so fills there are not meaningful.
    2013-2015 is still thin and is held out as a degraded-quality sample rather
    than being used to select parameters.
    """

    start_year: int = 2016
    end_year: int = 2026
    degraded_days: tuple[str, ...] = (
        "2014-06-11", "2017-11-13", "2018-10-21", "2019-01-15",
        "2020-02-27", "2021-12-05", "2022-01-02", "2025-09-17",
        "2026-01-31", "2026-03-15", "2026-03-16",
    )
    exclude_degraded: bool = False


@dataclass
class StrategyConfig:
    """Free-form per-strategy parameters, kept loose so the plugin interface
    does not need to know about any particular strategy's knobs."""

    name: str
    params: dict = field(default_factory=dict)

    def get(self, key, default=None):
        return self.params.get(key, default)
