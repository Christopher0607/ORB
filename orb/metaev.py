"""The meta-game: is buying evaluation accounts a positive-expectancy trade?

Two layers.

**Evaluation.** Attempts are repeated until one passes. Each calendar month
costs a subscription fee and includes one free reset; further resets are paid.
The expected cost of getting funded follows from the pass-rate distribution.

**Funded.** A funded account also carries a trailing drawdown, so it eventually
busts; its value is the sum of withdrawals taken before that happens.

A caveat that matters: the Combine numbers in :mod:`orb.config` are transcribed
from the user's own screenshots of the Topstep dashboard, but the funded-phase
payout mechanics below are *assumptions* -- payout caps, buffers and minimum
withdrawal cadence are modelled parametrically and swept, not asserted. Treat
the funded-side figures as scenario analysis rather than as fact.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FeeSchedule, PropFirmRules, TOPSTEP_50K
from .montecarlo import block_bootstrap
from .propfirm import DaySummary, simulate_combine

TRADING_DAYS_PER_MONTH = 21


@dataclass(frozen=True)
class FundedAssumptions:
    """Funded-account payout model. Every field here is an assumption."""

    trailing_drawdown: float = 2_000.0
    safety_buffer: float = 500.0        # profit retained above the floor
    payout_cap: float = 2_500.0         # per request; doubled when RTA is on
    rta_doubles_cap: bool = True
    min_days_between_payouts: int = 21
    min_winning_days: int = 2
    consistency_pct: float = 0.50
    max_days: int = 504                 # two years, then stop the simulation


@dataclass
class EvalCost:
    months: float
    paid_resets: float
    attempts: float
    days_to_fund: float


def expected_eval_cost(days: list[DaySummary], rules: PropFirmRules, contracts: int,
                       runs: int = 2_000, max_days_per_attempt: int = 250,
                       block: int = 20, seed: int = 11, dll_action: str = "lockout",
                       max_attempts: int = 24) -> EvalCost:
    """Repeat Combine attempts until one passes; average the cost drivers."""
    rng = np.random.default_rng(seed)
    months, resets, attempts, tdays = [], [], [], []

    for _ in range(runs):
        total_days, n_att = 0, 0
        while n_att < max_attempts:
            path = block_bootstrap(days, max_days_per_attempt, block, rng)
            o = simulate_combine(path, rules, contracts, start=0,
                                 max_days=max_days_per_attempt, dll_action=dll_action)
            n_att += 1
            total_days += o.days_used
            if o.passed:
                break
        m = max(1.0, np.ceil(total_days / TRADING_DAYS_PER_MONTH))
        # Each monthly rebill includes one free reset.
        paid = max(0.0, (n_att - 1) - m)
        months.append(m)
        resets.append(paid)
        attempts.append(n_att)
        tdays.append(total_days)

    return EvalCost(months=float(np.mean(months)), paid_resets=float(np.mean(resets)),
                    attempts=float(np.mean(attempts)), days_to_fund=float(np.mean(tdays)))


def simulate_funded(days: list[DaySummary], contracts: int, fa: FundedAssumptions,
                    rta: bool, rng: np.random.Generator, block: int = 20) -> dict:
    """Trade a funded account until it busts or the horizon ends; sum payouts."""
    path = block_bootstrap(days, fa.max_days, block, rng)
    cap = fa.payout_cap * (2.0 if (rta and fa.rta_doubles_cap) else 1.0)

    balance = 0.0
    peak = 0.0
    floor = -fa.trailing_drawdown
    withdrawn = 0.0
    best_day = 0.0
    win_days = 0
    since_payout = 0
    survived = 0

    for i, d in enumerate(path):
        low = d.low * contracts
        final = d.final * contracts
        if balance + low <= floor:
            survived = i
            break
        balance += final
        if final >= 200:
            win_days += 1
        best_day = max(best_day, final)
        peak = max(peak, balance)
        floor = max(floor, min(peak - fa.trailing_drawdown, 0.0))
        since_payout += 1
        survived = i + 1

        # Withdraw what sits above the buffer, subject to the payout rules.
        eligible = (since_payout >= fa.min_days_between_payouts
                    and win_days >= fa.min_winning_days
                    and balance > fa.safety_buffer)
        if eligible:
            ratio = best_day / balance if balance > 0 else float("inf")
            if ratio <= fa.consistency_pct:
                amount = min(balance - fa.safety_buffer, cap)
                if amount > 0:
                    withdrawn += amount
                    balance -= amount
                    peak = max(0.0, peak - amount)
                    floor = max(-fa.trailing_drawdown,
                                min(peak - fa.trailing_drawdown, 0.0))
                    since_payout = 0
                    best_day = 0.0
    return {"withdrawn": withdrawn, "days": survived}


def expected_funded_value(days: list[DaySummary], contracts: int,
                          fa: FundedAssumptions, rta: bool, runs: int = 2_000,
                          seed: int = 13, block: int = 20) -> dict:
    rng = np.random.default_rng(seed)
    outs = [simulate_funded(days, contracts, fa, rta, rng, block) for _ in range(runs)]
    w = np.array([o["withdrawn"] for o in outs])
    d = np.array([o["days"] for o in outs])
    # Withdrawals are heavy-tailed, so the mean is noisy; report its standard
    # error so that differences between contract sizes are not over-read.
    se = float(w.std(ddof=1) / np.sqrt(len(w))) if len(w) > 1 else float("nan")
    return {"mean_withdrawn": float(w.mean()), "se": se,
            "ci_lo": float(w.mean() - 1.96 * se), "ci_hi": float(w.mean() + 1.96 * se),
            "median_withdrawn": float(np.median(w)),
            "p10": float(np.percentile(w, 10)), "p90": float(np.percentile(w, 90)),
            "prob_any_payout": float((w > 0).mean()), "mean_days": float(d.mean())}


def compare_plans(days: list[DaySummary], rules: PropFirmRules, contracts: int,
                  plans: list[FeeSchedule], fa: FundedAssumptions | None = None,
                  runs: int = 2_000, dll_action: str = "lockout") -> pd.DataFrame:
    """Full expected value per plan, evaluation and funded phases combined."""
    fa = fa or FundedAssumptions()
    cost = expected_eval_cost(days, rules, contracts, runs=runs, dll_action=dll_action)
    funded = expected_funded_value(days, contracts, fa, rules.rta_enabled, runs=runs)

    rows = []
    for plan in plans:
        total_cost = plan.total_cost(int(round(cost.months)),
                                     int(round(cost.paid_resets)), activate=True)
        rows.append({
            "plan": plan.label,
            "months": round(cost.months, 2),
            "attempts": round(cost.attempts, 2),
            "paid_resets": round(cost.paid_resets, 2),
            "eval_cost": round(total_cost, 2),
            "E[withdrawn]": round(funded["mean_withdrawn"], 2),
            "median_withdrawn": round(funded["median_withdrawn"], 2),
            "prob_any_payout": round(funded["prob_any_payout"], 3),
            "EV": round(funded["mean_withdrawn"] - total_cost, 2),
        })
    return pd.DataFrame(rows)


def breakeven_months(a: FeeSchedule, b: FeeSchedule) -> float:
    """Months-plus-resets at which the cheaper-monthly plan overtakes the other."""
    dm = b.monthly - a.monthly
    da = a.activation - b.activation
    return float(da / dm) if dm else float("inf")
