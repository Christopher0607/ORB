"""Parameter search, scored on prop-evaluation outcomes rather than profit.

A configuration that makes more money is not necessarily one that passes more
often: the account dies on drawdown, and the consistency rule penalises exactly
the fat right tail that drives the profit. So the objective here is the pass
rate itself.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import CostModel, PropFirmRules, TOPSTEP_50K
from .engine import run_backtest, trades_frame
from .metrics import summarise_trades
from .propfirm import DaySummary, simulate_combine, summarise
from .strategies import build


def pass_rate(days: list[DaySummary], rules: PropFirmRules, contracts: int,
              max_days: int = 250, stride: int = 1,
              dll_action: str = "lockout") -> dict:
    """Empirical outcome of starting a Combine on each historical day.

    Note that the windows overlap heavily, so these outcomes are strongly
    dependent; the point estimate is fine but its confidence interval is much
    wider than an independent-sample formula would suggest. Use the block
    bootstrap in :mod:`orb.montecarlo` for interval estimates.
    """
    starts = range(0, max(0, len(days) - max_days), stride)
    outs = [simulate_combine(days, rules, contracts, start=s, max_days=max_days,
                             dll_action=dll_action) for s in starts]
    if not outs:
        return {"n": 0, "pass_rate": float("nan")}
    passed = [o for o in outs if o.passed]
    return {
        "n": len(outs),
        "pass_rate": float(np.mean([o.passed for o in outs])),
        "mll_rate": float(np.mean([o.fail_reason == "mll" for o in outs])),
        "dll_rate": float(np.mean([o.fail_reason == "dll" for o in outs])),
        "timeout_rate": float(np.mean([(not o.passed and not o.failed) for o in outs])),
        "blocked_rate": float(np.mean([o.blocked_by_consistency for o in outs])),
        "median_days": float(np.median([o.days_used for o in passed])) if passed else float("nan"),
        "mean_days": float(np.mean([o.days_used for o in passed])) if passed else float("nan"),
    }


def best_contracts(days: list[DaySummary], rules: PropFirmRules,
                   sizes=(1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50),
                   max_days: int = 250, stride: int = 1) -> pd.DataFrame:
    rows = []
    for n in sizes:
        r = pass_rate(days, rules, n, max_days=max_days, stride=stride)
        r["contracts"] = n
        rows.append(r)
    return pd.DataFrame(rows).set_index("contracts")


@dataclass
class GridSpec:
    strategy: str
    params: dict            # name -> list of values


def expand(spec: GridSpec) -> list[dict]:
    keys = list(spec.params)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(spec.params[k] for k in keys))]


def evaluate_config(sessions, strategy_name: str, params: dict, costs: CostModel,
                    rules: PropFirmRules = TOPSTEP_50K, contracts: int = 3,
                    max_days: int = 250, stride: int = 5) -> dict:
    """Backtest one configuration and score it on both money and pass rate."""
    strat = build(strategy_name, **params)
    res = run_backtest(sessions, strat, costs, 1)
    tf = trades_frame(res)
    if len(tf) == 0:
        return {**params, "n": 0}
    stats = summarise_trades(tf)
    days = summarise(res)
    pr = pass_rate(days, rules, contracts, max_days=max_days, stride=stride)
    return {
        **params,
        "n": stats["n"], "total": stats["total"], "mean": stats["mean"],
        "sharpe": stats["sharpe"], "max_dd": stats["max_dd"], "mar": stats["mar"],
        "win_rate": stats["win_rate"], "profit_factor": stats["profit_factor"],
        "skew": stats["skew"],
        "pass_rate": pr["pass_rate"], "mll_rate": pr["mll_rate"],
        "timeout_rate": pr["timeout_rate"], "blocked_rate": pr["blocked_rate"],
        "median_days": pr["median_days"],
    }
