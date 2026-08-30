"""Monte Carlo pass-rate estimation by block bootstrap.

Resampling individual days independently would destroy the serial structure of
the P&L and badly understate losing streaks -- which is precisely what kills a
trailing-drawdown account. Blocks of consecutive days are resampled instead, so
clustered losses survive into the synthetic histories.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import PropFirmRules, TOPSTEP_50K
from .propfirm import DaySummary, simulate_combine


@dataclass
class McResult:
    runs: int
    pass_rate: float
    pass_ci: tuple[float, float]
    mll_rate: float
    dll_rate: float
    timeout_rate: float
    blocked_rate: float
    median_days: float
    p25_days: float
    p75_days: float
    mean_profit: float
    dll_touch_rate: float
    days: np.ndarray


def block_bootstrap(days: list[DaySummary], length: int, block: int,
                    rng: np.random.Generator) -> list[DaySummary]:
    n = len(days)
    if n == 0:
        return []
    out: list[DaySummary] = []
    while len(out) < length:
        i = int(rng.integers(0, max(1, n - block)))
        out.extend(days[i:i + block])
    return out[:length]


def simulate(days: list[DaySummary], rules: PropFirmRules = TOPSTEP_50K,
             contracts: int = 3, runs: int = 10_000, max_days: int = 250,
             block: int = 20, seed: int = 7,
             dll_action: str = "lockout") -> McResult:
    rng = np.random.default_rng(seed)
    passed = np.zeros(runs, dtype=bool)
    mll = np.zeros(runs, dtype=bool)
    dll = np.zeros(runs, dtype=bool)
    timeout = np.zeros(runs, dtype=bool)
    blocked = np.zeros(runs, dtype=bool)
    used = np.zeros(runs, dtype=float)
    profit = np.zeros(runs, dtype=float)
    dll_touch = np.zeros(runs, dtype=bool)

    for k in range(runs):
        path = block_bootstrap(days, max_days, block, rng)
        o = simulate_combine(path, rules, contracts, start=0, max_days=max_days,
                             dll_action=dll_action)
        passed[k] = o.passed
        mll[k] = o.fail_reason == "mll"
        dll[k] = o.fail_reason == "dll"
        timeout[k] = (not o.passed) and (not o.failed)
        blocked[k] = o.blocked_by_consistency
        used[k] = o.days_used
        profit[k] = o.profit
        dll_touch[k] = o.dll_hits > 0

    p = float(passed.mean())
    se = float(np.sqrt(max(p * (1 - p), 1e-12) / runs))
    pd_ = used[passed]
    return McResult(
        runs=runs, pass_rate=p,
        pass_ci=(max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)),
        mll_rate=float(mll.mean()), dll_rate=float(dll.mean()),
        timeout_rate=float(timeout.mean()), blocked_rate=float(blocked.mean()),
        median_days=float(np.median(pd_)) if len(pd_) else float("nan"),
        p25_days=float(np.percentile(pd_, 25)) if len(pd_) else float("nan"),
        p75_days=float(np.percentile(pd_, 75)) if len(pd_) else float("nan"),
        mean_profit=float(profit.mean()),
        dll_touch_rate=float(dll_touch.mean()), days=pd_,
    )


def size_sweep(days: list[DaySummary], sizes, rules: PropFirmRules = TOPSTEP_50K,
               runs: int = 4_000, **kw) -> "object":
    import pandas as pd
    rows = []
    for n in sizes:
        r = simulate(days, rules, contracts=n, runs=runs, **kw)
        rows.append({"contracts": n, "pass_rate": r.pass_rate,
                     "ci_lo": r.pass_ci[0], "ci_hi": r.pass_ci[1],
                     "mll_rate": r.mll_rate, "dll_rate": r.dll_rate,
                     "timeout_rate": r.timeout_rate, "blocked_rate": r.blocked_rate,
                     "dll_touch_rate": r.dll_touch_rate,
                     "median_days": r.median_days})
    return pd.DataFrame(rows).set_index("contracts")


# --- null models ------------------------------------------------------------
# A pass rate means little on its own. A trailing-drawdown account has a
# non-trivial pass rate even with no edge at all, purely from barrier geometry:
# the target is $3,000 away and the floor $2,000, so a driftless walk still
# passes sometimes. These controls say how much of an observed pass rate is
# edge and how much is geometry.

def demean_days(days: list[DaySummary]) -> list[DaySummary]:
    """Strip the drift, keep the shape.

    Every day's P&L is shifted by the sample mean so expectancy is exactly
    zero, while the distribution's spread, skew and intraday excursions are
    preserved. The resulting pass rate is the "no edge" benchmark.
    """
    if not days:
        return []
    mu = float(np.mean([d.final for d in days]))
    return [DaySummary(d.date, d.final - mu, d.low - mu, d.high - mu, d.max_dd)
            for d in days]


def shuffled_sign_days(days: list[DaySummary], rng: np.random.Generator
                       ) -> list[DaySummary]:
    """Randomise each day's direction, preserving the magnitude distribution."""
    out = []
    for d in days:
        s = 1.0 if rng.random() < 0.5 else -1.0
        if s > 0:
            out.append(d)
        else:
            out.append(DaySummary(d.date, -d.final, -d.high, -d.low, d.max_dd))
    return out


def null_pass_rate(days: list[DaySummary], rules: PropFirmRules = TOPSTEP_50K,
                   contracts: int = 3, runs: int = 4_000, **kw) -> dict:
    """Pass rate of the demeaned (zero-expectancy) version of the same series."""
    r = simulate(demean_days(days), rules, contracts=contracts, runs=runs, **kw)
    return {"null_pass_rate": r.pass_rate, "null_mll": r.mll_rate,
            "null_timeout": r.timeout_rate, "null_blocked": r.blocked_rate}
