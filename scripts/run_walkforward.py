"""Anchored walk-forward: choose parameters only from the past, test on the
following year, and report the stitched out-of-sample record.

    uv run python scripts/run_walkforward.py --objective pass_rate
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orb.config import CostModel, TOPSTEP_50K  # noqa: E402
from orb.data import load_sessions  # noqa: E402
from orb.engine import run_backtest, trades_frame  # noqa: E402
from orb.metrics import summarise_trades  # noqa: E402
from orb.propfirm import summarise  # noqa: E402
from orb.search import pass_rate  # noqa: E402
from orb.strategies import build  # noqa: E402

CANDIDATES = {
    "ema_open": {
        "ema_period": [8, 12, 21],
        "signal_bar_minutes": [5, 15],
        "direction_mode": ["both", "long"],
        "stop_atr": [0.75, 1.0, 1.5, 2.0, None],
        "max_hold_minutes": [240, 360, None],
    },
}

_S = None
_C = None


def _init(y0, y1, slip):
    global _S, _C
    _S = load_sessions(y0, y1)
    _C = CostModel(slippage_ticks=slip)


def _score_job(job):
    strategy, params, test_year, objective, contracts, stride = job
    train = [s for s in _S if s.year < test_year]
    try:
        res = run_backtest(train, build(strategy, **params), _C, 1)
        tf = trades_frame(res)
        if len(tf) < 50:
            return (test_year, params, -np.inf)
        if objective == "pass_rate":
            sc = pass_rate(summarise(res), TOPSTEP_50K, contracts,
                           max_days=250, stride=stride)["pass_rate"]
        else:
            sc = summarise_trades(tf).get(objective, -np.inf)
        return (test_year, params, float(sc) if np.isfinite(sc) else -np.inf)
    except Exception:
        return (test_year, params, -np.inf)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="ema_open")
    ap.add_argument("--objective", default="pass_rate",
                    choices=["pass_rate", "mar", "sharpe", "total"])
    ap.add_argument("--start-year", type=int, default=2016)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--first-test-year", type=int, default=2019)
    ap.add_argument("--contracts", type=int, default=3)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--slippage-ticks", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 2))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    keys = list(CANDIDATES[a.strategy])
    combos = [dict(zip(keys, v)) for v in itertools.product(*(CANDIDATES[a.strategy][k] for k in keys))]
    test_years = list(range(a.first_test_year, a.end_year + 1))
    print(f"{a.strategy}: {len(combos)} candidates x {len(test_years)} folds, "
          f"objective={a.objective}, {a.contracts} MNQ")

    jobs = [(a.strategy, p, ty, a.objective, a.contracts, a.stride)
            for ty in test_years for p in combos]
    best: dict[int, tuple[dict, float]] = {}
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=_init,
                             initargs=(a.start_year, a.end_year, a.slippage_ticks)) as ex:
        for i, (ty, params, sc) in enumerate(ex.map(_score_job, jobs, chunksize=4), 1):
            if ty not in best or sc > best[ty][1]:
                best[ty] = (params, sc)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}")

    sessions = load_sessions(a.start_year, a.end_year)
    costs = CostModel(slippage_ticks=a.slippage_ticks)
    rows, oos_frames, oos_days = [], [], []
    for ty in test_years:
        if ty not in best:
            continue
        params, sc = best[ty]
        test = [s for s in sessions if s.year == ty]
        if not test:
            continue
        res = run_backtest(test, build(a.strategy, **params), costs, 1)
        tf = trades_frame(res)
        oos_frames.append(tf)
        oos_days.extend(summarise(res))
        net = tf["net_dollars"] if len(tf) else pd.Series(dtype=float)
        eq = net.cumsum()
        rows.append({"test_year": ty, "train": f"{a.start_year}-{ty-1}",
                     "train_score": round(sc, 4), "n": len(tf),
                     "oos_total": round(float(net.sum()), 0) if len(net) else 0,
                     "oos_max_dd": round(float((eq - eq.cummax()).min()), 0) if len(net) else 0,
                     **{f"p_{k}": v for k, v in params.items()}})

    folds = pd.DataFrame(rows)
    print("\n=== fold-by-fold (parameters chosen from the past only) ===")
    print(folds.to_string(index=False))

    oos = pd.concat([f for f in oos_frames if len(f)], ignore_index=True)
    st = summarise_trades(oos)
    print("\n=== stitched OUT-OF-SAMPLE record ===")
    for k in ("n", "total", "mean", "sharpe", "max_dd", "mar", "win_rate",
              "profit_factor", "skew"):
        print(f"  {k:14s} {st[k]:>12,.3f}")
    pr = pass_rate(oos_days, TOPSTEP_50K, a.contracts, max_days=250, stride=1)
    print(f"\n  OOS pass rate @ {a.contracts} MNQ: {100*pr['pass_rate']:.1f}%  "
          f"(mll {100*pr['mll_rate']:.1f}%, timeout {100*pr['timeout_rate']:.1f}%, "
          f"blocked {100*pr['blocked_rate']:.1f}%, median {pr['median_days']:.0f} days)")

    out = a.out or f"out/wf_{a.strategy}_{a.objective}"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(f"{out}_folds.csv", index=False)
    oos.to_csv(f"{out}_oos_trades.csv", index=False)
    print(f"\nwritten: {out}_folds.csv, {out}_oos_trades.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
