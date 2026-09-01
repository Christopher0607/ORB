"""Sweep exit rules on the validated entry, and plot the resulting frontier.

Win rate and payoff ratio are outputs of the exit rule, not inputs a trader
picks. This walks along the curve they trace -- earlier targets and partial
exits convert right tail into more frequent, smaller wins -- and asks the only
question that matters for an evaluation account: does any point on that curve
pass more often than the one we are on?

Everything about the entry is held fixed at the walk-forward validated
configuration, so the sweep measures exits and nothing else.
"""
from __future__ import annotations

import argparse
import json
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
from orb.montecarlo import null_pass_rate, simulate  # noqa: E402
from orb.propfirm import summarise  # noqa: E402
from orb.strategies import build  # noqa: E402

BASE = dict(ema_period=12, signal_bar_minutes=5, direction_mode="both",
            stop_atr=1.0, max_hold_minutes=360)


def variants() -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = [("基准 · 无止盈", {})]
    for t in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
        out.append((f"全额止盈 {t:g}R", {"target_atr": t}))
    for frac, label in ((1 / 3, "1/3"), (0.5, "1/2"), (2 / 3, "2/3")):
        for r in (1.0, 2.0, 3.0):
            out.append((f"部分止盈 {label} @ {r:g}R",
                        {"scale_out": ((round(frac, 4), r),)}))
    for r in (1.0, 2.0, 3.0):
        out.append((f"保本止损 @ {r:g}R", {"breakeven_at_r": r}))
    for after in (2.0, 3.0):
        for dist in (1.0, 2.0):
            out.append((f"移动止损 {after:g}R 后跟 {dist:g}R",
                        {"trail_after_r": after, "trail_distance_r": dist}))
    # A couple of combinations of the individually sensible pieces.
    out.append(("1/2 @ 2R + 保本", {"scale_out": ((0.5, 2.0),), "breakeven_at_r": 2.0}))
    out.append(("1/2 @ 2R + 移动 3R/2R",
                {"scale_out": ((0.5, 2.0),), "trail_after_r": 3.0,
                 "trail_distance_r": 2.0}))
    return out


_S = None
_C = None


def _init(y0, y1):
    global _S, _C
    _S = load_sessions(y0, y1)
    _C = CostModel()


def _row(job):
    label, extra, contracts, runs = job
    params = {**BASE, **extra}
    if "target_atr" in params:      # target is expressed in ATR, stop is 1xATR
        params["target_atr"] = params["target_atr"] * params["stop_atr"]
    res = run_backtest(_S, build("ema_open", **params), _C, 1)
    tf = trades_frame(res)
    if len(tf) < 100:
        return None
    net = tf["net_dollars"]
    wins, losses = net[net > 0], net[net < 0]
    payoff = (wins.mean() / -losses.mean()) if len(losses) and losses.mean() else np.nan
    st = summarise_trades(tf)
    days = summarise(res)
    mc = simulate(days, TOPSTEP_50K, contracts=contracts, runs=runs)
    nl = null_pass_rate(days, TOPSTEP_50K, contracts=contracts,
                        runs=max(1500, runs // 2))
    return {"label": label, "n": len(tf),
            "win_rate": 100 * len(wins) / len(tf), "payoff": payoff,
            "expectancy": net.mean(), "pf": st["profit_factor"],
            "total": net.sum(), "max_dd": st["max_dd"], "skew": st["skew"],
            "pass_pct": 100 * mc.pass_rate, "ci_lo": 100 * mc.pass_ci[0],
            "ci_hi": 100 * mc.pass_ci[1], "null": 100 * nl["null_pass_rate"],
            "edge": 100 * (mc.pass_rate - nl["null_pass_rate"]),
            "blocked": 100 * mc.blocked_rate, "med_days": mc.median_days,
            "params": json.dumps(extra, default=str)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contracts", type=int, default=2)
    ap.add_argument("--runs", type=int, default=4000)
    ap.add_argument("--start-year", type=int, default=2016)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 2))
    ap.add_argument("--out", default="out/exit_frontier.csv")
    a = ap.parse_args()

    vs = variants()
    print(f"{len(vs)} exit rules on the fixed entry, {a.contracts} MNQ, "
          f"{a.start_year}-{a.end_year}")
    jobs = [(lbl, ex, a.contracts, a.runs) for lbl, ex in vs]
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=_init,
                             initargs=(a.start_year, a.end_year)) as ex_:
        for i, r in enumerate(ex_.map(_row, jobs, chunksize=1), 1):
            if r:
                rows.append(r)
            if i % 6 == 0:
                print(f"  {i}/{len(jobs)}")

    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    base = df[df.label == "基准 · 无止盈"].iloc[0]
    df = df.sort_values("pass_pct", ascending=False)
    print(f"\n{'出场规则':26} {'胜率':>7} {'盈亏比':>8} {'期望':>8} {'PF':>6} "
          f"{'最大回撤':>9} {'通过率':>7} {'95%CI':>13} {'对照':>6}")
    for r in df.itertuples():
        star = " *" if r.ci_lo > base.ci_hi else ("  " if r.ci_hi > base.ci_lo else " -")
        print(f"{r.label:26} {r.win_rate:6.1f}% {r.payoff:7.2f}:1 ${r.expectancy:7.2f} "
              f"{r.pf:6.3f} ${r.max_dd:8.0f} {r.pass_pct:6.1f}% "
              f"[{r.ci_lo:4.1f},{r.ci_hi:4.1f}] {r.null:5.1f}%{star}")
    print("\n* = 95% 置信区间完全高于基准（真的更好）")
    print("- = 完全低于基准（真的更差）；无标记 = 区间重叠，区分不了")
    print(f"\nwritten {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
