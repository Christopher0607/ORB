"""Combine pass-rate simulation: size sweep, rule-variant sensitivity, and the
zero-edge control.

    uv run python scripts/run_propsim.py --contracts 3 --runs 10000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orb.config import CostModel, TOPSTEP_50K  # noqa: E402
from orb.data import load_sessions  # noqa: E402
from orb.engine import run_backtest, trades_frame  # noqa: E402
from orb.metrics import concentration, summarise_trades  # noqa: E402
from orb.montecarlo import null_pass_rate, simulate, size_sweep  # noqa: E402
from orb.propfirm import summarise  # noqa: E402
from orb.strategies import build  # noqa: E402

# The configuration that survives walk-forward: the rule exactly as specified
# (EMA12 against the first five-minute bar, both directions, six-hour hold)
# with the only tuned parameter being the stop, which walk-forward selection
# converges on at 1.0 x ATR14 from 2023 onward. The wider 180-configuration
# search scores better in sample and much worse out of it.
BEST = dict(ema_period=12, signal_bar_minutes=5, direction_mode="both",
            stop_atr=1.0, max_hold_minutes=360)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="ema_open")
    ap.add_argument("--contracts", type=int, default=3)
    ap.add_argument("--runs", type=int, default=10_000)
    ap.add_argument("--start-year", type=int, default=2016)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--slippage-ticks", type=float, default=1.0)
    ap.add_argument("--params", default=None, help="JSON overriding the config")
    ap.add_argument("--out", default="out/propsim")
    a = ap.parse_args()

    params = json.loads(a.params) if a.params else BEST
    sessions = load_sessions(a.start_year, a.end_year)
    costs = CostModel(slippage_ticks=a.slippage_ticks)
    res = run_backtest(sessions, build(a.strategy, **params), costs, 1)
    tf = trades_frame(res)
    days = summarise(res)

    print(f"strategy: {a.strategy} {params}")
    st = summarise_trades(tf)
    print(f"trades {st['n']}, net ${st['total']:,.0f} @1 MNQ, Sharpe {st['sharpe']:.2f}, "
          f"maxDD ${st['max_dd']:,.0f}, MAR {st['mar']:.2f}, skew {st['skew']:.1f}")
    con = concentration(tf)
    print(f"concentration: top-10 days = {100*con['top10_share']:.1f}% of profit; "
          f"{con['days_to_half_profit']} days make half of it")

    print(f"\n=== contract-size sweep ({a.runs//2} runs each) ===")
    sweep = size_sweep(days, [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50],
                       runs=max(1000, a.runs // 2))
    shown = sweep.copy()
    pct = [c for c in shown.columns if c != "median_days"]
    shown[pct] = (shown[pct] * 100).round(1)
    print(shown.round(1).to_string())
    best_n = int(sweep["pass_rate"].idxmax())
    print(f"\noptimal size: {best_n} MNQ  ->  {100*sweep.loc[best_n,'pass_rate']:.1f}% pass")

    print(f"\n=== rule-variant sensitivity at {a.contracts} MNQ ===")
    rows = []
    for basis in ("eod_closed", "intraday_unrealized"):
        for rta in (True, False):
            for dll in ("lockout", "fail"):
                if not rta and dll == "fail":
                    continue      # no daily limit exists when RTA is off
                rules = TOPSTEP_50K.with_trailing(basis).with_rta(rta)
                r = simulate(days, rules, contracts=a.contracts,
                             runs=max(1000, a.runs // 4), dll_action=dll)
                rows.append({"trailing": basis, "RTA": rta, "DLL": dll if rta else "n/a",
                             "pass%": round(100 * r.pass_rate, 1),
                             "mll%": round(100 * r.mll_rate, 1),
                             "dll%": round(100 * r.dll_rate, 1),
                             "timeout%": round(100 * r.timeout_rate, 1),
                             "blocked%": round(100 * r.blocked_rate, 1),
                             "medDays": r.median_days})
    variants = pd.DataFrame(rows)
    print(variants.to_string(index=False))

    print(f"\n=== slippage sensitivity at {a.contracts} MNQ ===")
    srows = []
    for slip in (0.5, 1.0, 2.0, 3.0):
        c2 = CostModel(slippage_ticks=slip)
        d2 = summarise(run_backtest(sessions, build(a.strategy, **params), c2, 1))
        r = simulate(d2, TOPSTEP_50K, contracts=a.contracts, runs=max(1000, a.runs // 4))
        t2 = trades_frame(run_backtest(sessions, build(a.strategy, **params), c2, 1))
        srows.append({"slippage_ticks_per_side": slip,
                      "net@1MNQ": round(float(t2["net_dollars"].sum())),
                      "pass%": round(100 * r.pass_rate, 1),
                      "medDays": r.median_days})
    slipdf = pd.DataFrame(srows)
    print(slipdf.to_string(index=False))

    print(f"\n=== zero-edge control at {a.contracts} MNQ ===")
    real = simulate(days, TOPSTEP_50K, contracts=a.contracts, runs=a.runs)
    null = null_pass_rate(days, TOPSTEP_50K, contracts=a.contracts,
                          runs=max(2000, a.runs // 2))
    print(f"  strategy   {100*real.pass_rate:5.1f}%  "
          f"[95% CI {100*real.pass_ci[0]:.1f}-{100*real.pass_ci[1]:.1f}]")
    print(f"  zero edge  {100*null['null_pass_rate']:5.1f}%   "
          f"(same volatility and shape, drift removed)")
    print(f"  edge       {100*(real.pass_rate-null['null_pass_rate']):+5.1f} pp")
    print(f"  days to pass: median {real.median_days:.0f} "
          f"(p25 {real.p25_days:.0f}, p75 {real.p75_days:.0f})")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(f"{a.out}_size_sweep.csv")
    variants.to_csv(f"{a.out}_rule_variants.csv", index=False)
    slipdf.to_csv(f"{a.out}_slippage.csv", index=False)
    tf.to_csv(f"{a.out}_trades.csv", index=False)
    print(f"\nwritten under {a.out}_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
