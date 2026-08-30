"""Is buying Topstep evaluations a positive-expectancy trade, and which plan?

    uv run python scripts/run_meta_ev.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orb.config import (CostModel, NO_ACTIVATION_FEE, STANDARD,  # noqa: E402
                        TOPSTEP_50K)
from orb.data import load_sessions  # noqa: E402
from orb.engine import run_backtest  # noqa: E402
from orb.metaev import (FundedAssumptions, breakeven_months,  # noqa: E402
                        expected_eval_cost, expected_funded_value)
from orb.montecarlo import simulate  # noqa: E402
from orb.propfirm import summarise  # noqa: E402
from orb.strategies import build  # noqa: E402

BEST = dict(ema_period=8, signal_bar_minutes=5, direction_mode="long",
            stop_atr=0.75, max_hold_minutes=None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="ema_open")
    ap.add_argument("--contracts", type=int, default=3)
    ap.add_argument("--runs", type=int, default=2_000)
    ap.add_argument("--params", default=None)
    ap.add_argument("--out", default="out/meta_ev")
    a = ap.parse_args()

    params = json.loads(a.params) if a.params else BEST
    sessions = load_sessions(2016, 2026)
    days = summarise(run_backtest(sessions, build(a.strategy, **params),
                                  CostModel(), 1))

    be = breakeven_months(STANDARD, NO_ACTIVATION_FEE)
    print("=== plan comparison (identical trading rules; fees differ) ===")
    print(f"  Standard          ${STANDARD.monthly:.0f}/mo, reset ${STANDARD.reset:.0f}, "
          f"activation ${STANDARD.activation:.0f}")
    print(f"  No Activation Fee ${NO_ACTIVATION_FEE.monthly:.0f}/mo, "
          f"reset ${NO_ACTIVATION_FEE.reset:.0f}, activation ${NO_ACTIVATION_FEE.activation:.0f}")
    print(f"  Standard is cheaper only once months + paid resets exceeds {be:.2f}")

    print(f"\n=== expected cost of getting funded ({a.contracts} MNQ) ===")
    rows = []
    for n in (1, 2, 3, 4, 5, 8):
        mc = simulate(days, TOPSTEP_50K, contracts=n, runs=max(1500, a.runs))
        cost = expected_eval_cost(days, TOPSTEP_50K, n, runs=a.runs)
        s_cost = STANDARD.total_cost(int(round(cost.months)), int(round(cost.paid_resets)))
        n_cost = NO_ACTIVATION_FEE.total_cost(int(round(cost.months)),
                                              int(round(cost.paid_resets)))
        rows.append({"contracts": n, "pass%": round(100 * mc.pass_rate, 1),
                     "attempts": round(cost.attempts, 2),
                     "months": round(cost.months, 2),
                     "paid_resets": round(cost.paid_resets, 2),
                     "Standard$": round(s_cost),
                     "NoActFee$": round(n_cost),
                     "cheaper": "Standard" if s_cost < n_cost else "NoActFee"})
    costs_df = pd.DataFrame(rows)
    print(costs_df.to_string(index=False))

    print("\n=== funded-phase value (ASSUMPTIONS, not screenshot-confirmed) ===")
    fa = FundedAssumptions()
    frows = []
    for cap in (1_500.0, 2_500.0, 5_000.0):
        for rta in (True, False):
            f = expected_funded_value(days, a.contracts,
                                      FundedAssumptions(payout_cap=cap), rta,
                                      runs=a.runs)
            frows.append({"payout_cap": cap, "RTA(2x cap)": rta,
                          "E[withdrawn]": round(f["mean_withdrawn"]),
                          "median": round(f["median_withdrawn"]),
                          "P(any payout)": round(f["prob_any_payout"], 3),
                          "mean_days_alive": round(f["mean_days"])})
    funded_df = pd.DataFrame(frows)
    print(funded_df.to_string(index=False))

    print(f"\n=== end-to-end EV per account attempt ({a.contracts} MNQ) ===")
    cost = expected_eval_cost(days, TOPSTEP_50K, a.contracts, runs=a.runs)
    ev_rows = []
    for plan in (STANDARD, NO_ACTIVATION_FEE):
        c = plan.total_cost(int(round(cost.months)), int(round(cost.paid_resets)))
        for cap in (1_500.0, 2_500.0, 5_000.0):
            f = expected_funded_value(days, a.contracts,
                                      FundedAssumptions(payout_cap=cap), True,
                                      runs=a.runs)
            ev_rows.append({"plan": plan.label, "payout_cap": cap,
                            "cost": round(c), "E[withdrawn]": round(f["mean_withdrawn"]),
                            "EV": round(f["mean_withdrawn"] - c)})
    ev_df = pd.DataFrame(ev_rows)
    print(ev_df.to_string(index=False))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    costs_df.to_csv(f"{a.out}_costs.csv", index=False)
    funded_df.to_csv(f"{a.out}_funded.csv", index=False)
    ev_df.to_csv(f"{a.out}_ev.csv", index=False)
    print(f"\nwritten under {a.out}_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
