"""Compare every strategy family on one footing.

The question this answers: does a higher win rate buy a higher probability of
passing an evaluation? Win rate on its own is easy to move -- widening a stop
or fading instead of following will do it -- so the table below always carries
the payoff ratio beside it, and always carries the zero-edge control beside the
pass rate. A pass rate quoted without its control is not a result.
"""
from __future__ import annotations

import argparse
import glob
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
from orb.strategies import REGISTRY, build  # noqa: E402

PARAM_COLS = {
    "ema_open": ["ema_period", "signal_bar_minutes", "direction_mode", "stop_atr",
                 "max_hold_minutes"],
    "orb": ["or_minutes", "direction_mode", "stop_mode", "stop_mult", "target_r",
            "max_hold_minutes"],
    "gap": ["mode", "min_gap_atr", "stop_atr", "max_hold_minutes"],
    "prior_day": ["direction_mode", "stop_atr", "max_hold_minutes"],
    "vwap": ["decide_after_minutes", "direction_mode", "stop_atr", "max_hold_minutes"],
    "vwap_revert": ["stretch_atr", "stop_atr", "target_frac", "max_hold_minutes"],
    "failed_breakout": ["or_minutes", "stop_atr", "target_mode", "max_hold_minutes"],
    "open_drive_fade": ["min_drive_atr", "stop_atr", "target_atr", "max_hold_minutes"],
    "range_fade": ["or_minutes", "max_atr_ratio", "stop_atr", "target_mode",
                   "max_hold_minutes"],
}

_S = None
_C = None


def _init(y0, y1):
    global _S, _C
    _S = load_sessions(y0, y1)
    _C = CostModel()


def _row(job):
    label, strategy, params, contracts, runs = job
    tf = trades_frame(run_backtest(_S, build(strategy, **params), _C, 1))
    if len(tf) < 100:
        return None
    net = tf["net_dollars"]
    wins, losses = net[net > 0], net[net < 0]
    payoff = (wins.mean() / -losses.mean()) if len(losses) and losses.mean() else np.nan
    st = summarise_trades(tf)

    days = summarise(run_backtest(_S, build(strategy, **params), _C, 1))
    mc = simulate(days, TOPSTEP_50K, contracts=contracts, runs=runs)
    nl = null_pass_rate(days, TOPSTEP_50K, contracts=contracts, runs=max(1500, runs // 2))
    return {
        "label": label, "strategy": strategy, "n": len(tf),
        "win_rate": 100 * len(wins) / len(tf), "payoff": payoff,
        "expectancy": net.mean(), "pf": st["profit_factor"],
        "total": net.sum(), "max_dd": st["max_dd"], "skew": st["skew"],
        "pass_pct": 100 * mc.pass_rate, "ci_lo": 100 * mc.pass_ci[0],
        "ci_hi": 100 * mc.pass_ci[1],
        "null": 100 * nl["null_pass_rate"],
        "edge": 100 * (mc.pass_rate - nl["null_pass_rate"]),
        "blocked": 100 * mc.blocked_rate, "med_days": mc.median_days,
        "params": json.dumps(params),
    }


def candidates(top_n: int) -> list[tuple]:
    """Best configs per family, taken from the grids already computed."""
    out = []
    for path in sorted(glob.glob("out/grid_*.csv")):
        fam = Path(path).stem.replace("grid_", "")
        if fam not in REGISTRY:
            continue
        d = pd.read_csv(path)
        d = d[d["n"] > 200]
        if d.empty:
            continue
        cols = [c for c in PARAM_COLS.get(fam, []) if c in d.columns]
        seen = set()
        # Take the best by pass rate and by profit factor: a family can look
        # good on one and poor on the other, and both are worth seeing.
        for metric in ("pass_rate", "profit_factor"):
            if metric not in d.columns:
                continue
            for _, r in d.nlargest(top_n, metric).iterrows():
                params = {}
                for c in cols:
                    v = r[c]
                    if pd.isna(v):
                        params[c] = None
                    elif isinstance(v, (np.integer, int)) or (
                            isinstance(v, float) and float(v).is_integer()
                            and c not in ("stop_atr", "stop_mult", "target_r",
                                          "stretch_atr", "target_frac", "min_gap_atr",
                                          "min_drive_atr", "target_atr", "max_atr_ratio")):
                        params[c] = int(v)
                    else:
                        params[c] = float(v) if not isinstance(v, str) else v
                key = (fam, json.dumps(params, sort_keys=True))
                if key in seen:
                    continue
                seen.add(key)
                out.append((f"{fam} · best {metric}", fam, params))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contracts", type=int, default=2)
    ap.add_argument("--runs", type=int, default=4000)
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--start-year", type=int, default=2016)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 2))
    ap.add_argument("--out", default="out/strategy_compare.csv")
    a = ap.parse_args()

    cands = candidates(a.top)
    print(f"{len(cands)} candidate configs across "
          f"{len({c[1] for c in cands})} families, {a.contracts} MNQ")

    jobs = [(lbl, fam, p, a.contracts, a.runs) for lbl, fam, p in cands]
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=_init,
                             initargs=(a.start_year, a.end_year)) as ex:
        for i, r in enumerate(ex.map(_row, jobs, chunksize=1), 1):
            if r:
                rows.append(r)
            if i % 5 == 0:
                print(f"  {i}/{len(jobs)}")

    df = pd.DataFrame(rows).sort_values("edge", ascending=False)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    print(f"\n{'配置':30} {'笔数':>6} {'胜率':>7} {'盈亏比':>8} {'期望':>8} "
          f"{'PF':>6} {'最大回撤':>9} {'通过率':>7} {'对照':>6} {'边缘':>7}")
    for r in df.itertuples():
        print(f"{r.label:30} {r.n:6d} {r.win_rate:6.1f}% {r.payoff:7.2f}:1 "
              f"${r.expectancy:7.2f} {r.pf:6.3f} ${r.max_dd:8.0f} "
              f"{r.pass_pct:6.1f}% {r.null:5.1f}% {r.edge:+6.1f}pp")
    print(f"\nwritten {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
