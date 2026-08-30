"""Single-configuration backtest with the headline statistics.

    uv run python scripts/run_backtest.py --strategy ema_open
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orb.config import CostModel, TOPSTEP_50K  # noqa: E402
from orb.data import load_sessions  # noqa: E402
from orb.engine import run_backtest, trades_frame  # noqa: E402
from orb.metrics import by_year, concentration, summarise_trades  # noqa: E402
from orb.montecarlo import null_pass_rate, simulate  # noqa: E402
from orb.propfirm import summarise  # noqa: E402
from orb.strategies import build  # noqa: E402

DEFAULTS = {
    "ema_open": dict(ema_period=12, signal_bar_minutes=5, direction_mode="both",
                     stop_atr=1.0, max_hold_minutes=360),
    "orb": dict(or_minutes=15, stop_mode="range_edge"),
    "gap": dict(mode="continuation", min_gap_atr=0.5, stop_atr=1.0),
    "prior_day": dict(stop_atr=1.0, max_hold_minutes=360),
    "vwap": dict(decide_after_minutes=30, stop_atr=1.0, max_hold_minutes=360),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="ema_open")
    ap.add_argument("--params", default=None, help="JSON overriding the defaults")
    ap.add_argument("--start-year", type=int, default=2016)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--contracts", type=int, default=2)
    ap.add_argument("--slippage-ticks", type=float, default=1.0)
    ap.add_argument("--runs", type=int, default=4000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    params = json.loads(a.params) if a.params else DEFAULTS.get(a.strategy, {})
    sessions = load_sessions(a.start_year, a.end_year)
    costs = CostModel(slippage_ticks=a.slippage_ticks)
    res = run_backtest(sessions, build(a.strategy, **params), costs, 1)
    tf = trades_frame(res)

    print(f"{a.strategy}  {params}")
    print(f"{len(sessions)} sessions, {a.start_year}-{a.end_year}, "
          f"slippage {a.slippage_ticks} tick/side\n")

    st = summarise_trades(tf)
    for k in ("n", "total", "mean", "std", "sharpe", "max_dd", "mar", "win_rate",
              "profit_factor", "payoff", "skew", "best_day", "worst_day"):
        print(f"  {k:14s} {st[k]:>12,.3f}")

    print("\nper year (1 MNQ):")
    print(by_year(tf).to_string())

    con = concentration(tf)
    print(f"\nconcentration: top-10 days are {100*con['top10_share']:.1f}% of profit; "
          f"{con['days_to_half_profit']} days make half of it; "
          f"best single day is {100*con['best_day_share']:.1f}%")

    print(f"\nexit mix: {tf['exit_reason'].value_counts(normalize=True).round(3).to_dict()}")
    print(f"direction: {tf.groupby('direction')['net_dollars'].agg(['size','sum','mean']).round(2).to_dict()}")

    days = summarise(res)
    r = simulate(days, TOPSTEP_50K, contracts=a.contracts, runs=a.runs)
    nl = null_pass_rate(days, TOPSTEP_50K, contracts=a.contracts, runs=a.runs)
    print(f"\nTopstep 50K Combine at {a.contracts} MNQ:")
    print(f"  pass {100*r.pass_rate:.1f}% [CI {100*r.pass_ci[0]:.1f}-{100*r.pass_ci[1]:.1f}]"
          f"   zero-edge control {100*nl['null_pass_rate']:.1f}%"
          f"   edge {100*(r.pass_rate-nl['null_pass_rate']):+.1f}pp")
    print(f"  bust {100*r.mll_rate:.1f}%, timeout {100*r.timeout_rate:.1f}%, "
          f"blocked by consistency {100*r.blocked_rate:.1f}%")
    print(f"  days to pass: median {r.median_days:.0f} "
          f"(p25 {r.p25_days:.0f}, p75 {r.p75_days:.0f})")

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        tf.to_csv(a.out, index=False)
        print(f"\ntrades written to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
