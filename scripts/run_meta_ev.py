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

    print("\n=== end-to-end EV by contract size and plan ===")
    print("(cost falls with size because fewer months of subscription are paid,")
    print(" so the EV-optimal size need not equal the pass-rate-optimal size)")
    ev_rows = []
    for n in (1, 2, 3, 4, 5, 6, 8, 10):
        mc = simulate(days, TOPSTEP_50K, contracts=n, runs=max(1500, a.runs))
        cost = expected_eval_cost(days, TOPSTEP_50K, n, runs=a.runs)
        f = expected_funded_value(days, n, FundedAssumptions(), True, runs=a.runs)
        row = {"contracts": n, "pass%": round(100 * mc.pass_rate, 1),
               "medDays": mc.median_days, "months": round(cost.months, 1),
               "E[withdrawn]": round(f["mean_withdrawn"]),
               "+/-95%": round(1.96 * f["se"])}
        for plan in (STANDARD, NO_ACTIVATION_FEE):
            c = plan.total_cost(int(round(cost.months)), int(round(cost.paid_resets)))
            row[f"{plan.label}_cost"] = round(c)
            row[f"{plan.label}_EV"] = round(f["mean_withdrawn"] - c)
        ev_rows.append(row)
    ev_df = pd.DataFrame(ev_rows)
    print(ev_df.to_string(index=False))
    ev_df["best_EV"] = ev_df[["Standard_EV", "No Activation Fee_EV"]].max(axis=1)
    top = ev_df.loc[ev_df["best_EV"].idxmax()]
    # Anything within one interval width of the top is statistically tied.
    tied = ev_df[ev_df["best_EV"] >= top["best_EV"] - 1.96 * top["+/-95%"] / 1.96 - top["+/-95%"]]
    print(f"\nhighest point estimate: {int(top['contracts'])} MNQ "
          f"(EV ${int(top['best_EV']):,}), but sizes "
          f"{sorted(int(c) for c in tied['contracts'])} are within noise of it -- "
          f"the payout distribution is heavy-tailed and these differences are "
          f"not statistically separable.")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    costs_df.to_csv(f"{a.out}_costs.csv", index=False)
    funded_df.to_csv(f"{a.out}_funded.csv", index=False)
    ev_df.to_csv(f"{a.out}_ev.csv", index=False)
    print(f"\nwritten under {a.out}_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
