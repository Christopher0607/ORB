"""Walk-forward over the stop size only.

The broad search in ``run_walkforward.py`` chooses among 180 configurations and
overfits badly. This asks a narrower and more realistic question: taking the
rule as specified -- EMA12 against the first five-minute bar, both directions,
six-hour hold -- and tuning nothing but the protective stop, does the edge
survive out of sample?
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orb.config import CostModel, TOPSTEP_50K  # noqa: E402
from orb.data import load_sessions  # noqa: E402
from orb.engine import run_backtest, trades_frame  # noqa: E402
from orb.metrics import summarise_trades  # noqa: E402
from orb.montecarlo import null_pass_rate, simulate  # noqa: E402
from orb.propfirm import summarise  # noqa: E402
from orb.search import pass_rate  # noqa: E402
from orb.strategies import build  # noqa: E402

STOPS = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, None]
FIXED = dict(ema_period=12, signal_bar_minutes=5, direction_mode="both",
             max_hold_minutes=360)

# The exit-rule sweep found one variant whose pass-rate interval sits entirely
# above the baseline: a breakeven stop armed at 3R. That was one pick out of 26
# tried, so before believing it, it gets chosen out of sample the same way the
# stop width was -- from data strictly before the year being tested.
BREAKEVENS = [None, 1.0, 2.0, 3.0, 4.0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contracts", type=int, default=3)
    ap.add_argument("--first-test-year", type=int, default=2019)
    ap.add_argument("--objective", default="mar", choices=["mar", "pass_rate", "sharpe"])
    ap.add_argument("--runs", type=int, default=4000)
    ap.add_argument("--knob", default="stop", choices=["stop", "breakeven"],
                    help="which single parameter to choose out of sample")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out is None:
        a.out = f"out/wf_restricted_{a.knob}"

    sessions = load_sessions(2016, 2026)
    costs = CostModel()
    rows, oos_frames, oos_days = [], [], []

    for ty in range(a.first_test_year, 2027):
        train = [s for s in sessions if s.year < ty]
        test = [s for s in sessions if s.year == ty]
        if not test or not train:
            continue
        grid = STOPS if a.knob == "stop" else BREAKEVENS
        best, best_sc = None, -1e18
        for st in grid:
            kw = dict(stop_atr=st) if a.knob == "stop" else dict(
                stop_atr=1.0, breakeven_at_r=st)
            res = run_backtest(train, build("ema_open", **kw, **FIXED), costs, 1)
            tf = trades_frame(res)
            if len(tf) < 50:
                continue
            if a.objective == "pass_rate":
                sc = pass_rate(summarise(res), TOPSTEP_50K, a.contracts, stride=3)["pass_rate"]
            else:
                sc = summarise_trades(tf).get(a.objective, -1e18)
            if sc > best_sc:
                best, best_sc = st, sc
        kw = dict(stop_atr=best) if a.knob == "stop" else dict(
            stop_atr=1.0, breakeven_at_r=best)
        res = run_backtest(test, build("ema_open", **kw, **FIXED), costs, 1)
        tf = trades_frame(res)
        oos_frames.append(tf)
        oos_days.extend(summarise(res))
        net = tf["net_dollars"]
        eq = net.cumsum()
        rows.append({"test_year": ty, f"chosen_{a.knob}": best,
                     "train_score": round(best_sc, 3), "n": len(tf),
                     "oos_total": round(float(net.sum())),
                     "oos_max_dd": round(float((eq - eq.cummax()).min()))})

    folds = pd.DataFrame(rows)
    print(f"=== {a.knob} chosen from the past only ===")
    print(folds.to_string(index=False))

    oos = pd.concat(oos_frames, ignore_index=True)
    st = summarise_trades(oos)
    print("\n=== stitched OUT-OF-SAMPLE ===")
    for k in ("n", "total", "mean", "sharpe", "max_dd", "mar", "win_rate",
              "profit_factor", "skew"):
        print(f"  {k:14s} {st[k]:>12,.3f}")

    print("\n=== OOS Combine outcome vs the zero-edge control ===")
    for n in (1, 2, 3, 4, 5, 8):
        r = simulate(oos_days, TOPSTEP_50K, contracts=n, runs=a.runs)
        nl = null_pass_rate(oos_days, TOPSTEP_50K, contracts=n, runs=a.runs)
        print(f"  {n:2d} MNQ: pass {100*r.pass_rate:5.1f}%  "
              f"[CI {100*r.pass_ci[0]:.1f}-{100*r.pass_ci[1]:.1f}]  "
              f"null {100*nl['null_pass_rate']:5.1f}%  "
              f"edge {100*(r.pass_rate-nl['null_pass_rate']):+5.1f}pp  "
              f"median {r.median_days:.0f}d")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(f"{a.out}_folds.csv", index=False)
    oos.to_csv(f"{a.out}_oos_trades.csv", index=False)
    print(f"\nwritten: {a.out}_folds.csv, {a.out}_oos_trades.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
