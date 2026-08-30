"""Anchored walk-forward.

The grid search picks whatever configuration looked best on the data it was
shown, which is not evidence that it will keep working. Here parameters are
chosen only from data strictly before the year being tested, and the reported
curve is the concatenation of those out-of-sample years.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import CostModel, PropFirmRules, TOPSTEP_50K
from .engine import run_backtest, trades_frame
from .metrics import summarise_trades
from .propfirm import summarise
from .search import pass_rate
from .strategies import build


@dataclass
class WalkForwardFold:
    test_year: int
    train_years: tuple[int, int]
    chosen: dict
    train_score: float
    test_trades: pd.DataFrame
    test_days: list


def _score(sessions, strategy: str, params: dict, costs: CostModel,
           rules: PropFirmRules, contracts: int, objective: str,
           stride: int) -> float:
    strat = build(strategy, **params)
    res = run_backtest(sessions, strat, costs, 1)
    tf = trades_frame(res)
    if len(tf) < 30:
        return -np.inf
    if objective == "pass_rate":
        return pass_rate(summarise(res), rules, contracts,
                         max_days=250, stride=stride)["pass_rate"]
    stats = summarise_trades(tf)
    val = stats.get(objective, np.nan)
    return -np.inf if not np.isfinite(val) else float(val)


def walk_forward(sessions, strategy: str, candidates: list[dict], costs: CostModel,
                 first_test_year: int = 2019, last_test_year: int = 2026,
                 rules: PropFirmRules = TOPSTEP_50K, contracts: int = 3,
                 objective: str = "pass_rate", stride: int = 5,
                 min_train_years: int = 3) -> tuple[list[WalkForwardFold], pd.DataFrame]:
    """Select on an expanding window, test on the following year."""
    years = sorted({s.year for s in sessions})
    folds: list[WalkForwardFold] = []

    for ty in range(first_test_year, last_test_year + 1):
        train = [s for s in sessions if s.year < ty]
        test = [s for s in sessions if s.year == ty]
        if not test or len({s.year for s in train}) < min_train_years:
            continue

        best, best_score = None, -np.inf
        for p in candidates:
            sc = _score(train, strategy, p, costs, rules, contracts, objective, stride)
            if sc > best_score:
                best, best_score = p, sc
        if best is None:
            continue

        strat = build(strategy, **best)
        res = run_backtest(test, strat, costs, 1)
        folds.append(WalkForwardFold(
            test_year=ty, train_years=(min(years), ty - 1), chosen=best,
            train_score=float(best_score), test_trades=trades_frame(res),
            test_days=summarise(res)))

    frames = [f.test_trades for f in folds if len(f.test_trades)]
    oos = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return folds, oos


def fold_table(folds: list[WalkForwardFold]) -> pd.DataFrame:
    rows = []
    for f in folds:
        tf = f.test_trades
        net = tf["net_dollars"] if len(tf) else pd.Series(dtype=float)
        eq = net.cumsum()
        rows.append({
            "test_year": f.test_year,
            "train": f"{f.train_years[0]}-{f.train_years[1]}",
            "train_score": round(f.train_score, 4),
            "n": len(tf),
            "oos_total": round(float(net.sum()), 0) if len(net) else 0.0,
            "oos_mean": round(float(net.mean()), 2) if len(net) else 0.0,
            "oos_max_dd": round(float((eq - eq.cummax()).min()), 0) if len(net) else 0.0,
            **{f"p_{k}": v for k, v in f.chosen.items()},
        })
    return pd.DataFrame(rows)


def stability(grid: pd.DataFrame, by: list[str], value: str = "pass_rate"
              ) -> pd.DataFrame:
    """Pivot a grid result so neighbouring parameters can be eyeballed.

    An isolated peak surrounded by poor cells is a fitting artefact; a broad
    plateau is a finding.
    """
    if grid.empty or not set(by).issubset(grid.columns):
        return pd.DataFrame()
    return grid.pivot_table(index=by[0], columns=by[1] if len(by) > 1 else None,
                            values=value, aggfunc="mean")
