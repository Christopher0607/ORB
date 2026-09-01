"""Grid-search a strategy, scoring configurations by Combine pass rate.

    uv run python scripts/run_grid.py --strategy ema_open --out out/grid_ema.csv
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orb.config import CostModel, TOPSTEP_50K  # noqa: E402
from orb.data import load_sessions  # noqa: E402
from orb.search import GridSpec, evaluate_config, expand  # noqa: E402

GRIDS = {
    "ema_open": GridSpec("ema_open", {
        "ema_period": [8, 12, 21, 50],
        "signal_bar_minutes": [5, 15, 30],
        "direction_mode": ["both", "long"],
        "stop_atr": [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, None],
        "max_hold_minutes": [120, 240, 360, None],
    }),
    "orb": GridSpec("orb", {
        "or_minutes": [5, 15, 30, 60],
        "direction_mode": ["both", "long"],
        "stop_mode": ["range_edge", "range_mult"],
        "stop_mult": [0.5, 1.0],
        "target_r": [None, 2.0],
        "max_hold_minutes": [360, None],
    }),
    "gap": GridSpec("gap", {
        "mode": ["continuation", "fade"],
        "min_gap_atr": [0.25, 0.5, 1.0],
        "stop_atr": [0.5, 1.0, 2.0],
        "max_hold_minutes": [240, 360, None],
    }),
    "prior_day": GridSpec("prior_day", {
        "direction_mode": ["both", "long"],
        "stop_atr": [0.5, 1.0, 2.0],
        "max_hold_minutes": [240, 360, None],
    }),
    # Mean-reversion families get the same search budget the momentum families
    # had, so a comparison between them is not tuned-vs-untuned.
    "vwap_revert": GridSpec("vwap_revert", {
        "stretch_atr": [1.0, 1.5, 2.0, 2.5, 3.0],
        "stop_atr": [1.0, 1.5, 2.0, 3.0],
        "target_frac": [0.5, 0.75, 1.0],
        "max_hold_minutes": [120, 180, 240, None],
    }),
    "failed_breakout": GridSpec("failed_breakout", {
        "or_minutes": [5, 15, 30],
        "stop_atr": [1.0, 1.5, 2.0, 3.0],
        "target_mode": ["midpoint", "opposite"],
        "max_hold_minutes": [120, 240, None],
    }),
    "open_drive_fade": GridSpec("open_drive_fade", {
        "min_drive_atr": [0.5, 1.0, 1.5, 2.0],
        "stop_atr": [1.0, 2.0, 3.0],
        "target_atr": [0.5, 1.0, 2.0],
        "max_hold_minutes": [60, 120, 180, 360],
    }),
    "range_fade": GridSpec("range_fade", {
        "or_minutes": [15, 30, 60],
        "max_atr_ratio": [0.7, 0.9, 1.1],
        "stop_atr": [1.0, 1.5, 2.0],
        "target_mode": ["midpoint", "opposite"],
        "max_hold_minutes": [120, 240, None],
    }),
    "vwap": GridSpec("vwap", {
        "decide_after_minutes": [15, 30, 60],
        "direction_mode": ["both", "long"],
        "stop_atr": [0.5, 1.0, 2.0],
        "max_hold_minutes": [240, 360, None],
    }),
}

_SESSIONS = None
_ARGS = None


def _init(y0, y1, slippage, stop_extra):
    global _SESSIONS, _ARGS
    _SESSIONS = load_sessions(y0, y1)
    _ARGS = CostModel(slippage_ticks=slippage, stop_extra_slippage_ticks=stop_extra)


def _work(job):
    strategy, params, contracts, stride = job
    try:
        return evaluate_config(_SESSIONS, strategy, params, _ARGS,
                               TOPSTEP_50K, contracts=contracts, stride=stride)
    except Exception as exc:  # pragma: no cover
        return {**params, "n": 0, "error": str(exc)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="ema_open", choices=sorted(GRIDS))
    ap.add_argument("--start-year", type=int, default=2016)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--contracts", type=int, default=3)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--slippage-ticks", type=float, default=1.0)
    ap.add_argument("--stop-extra-slippage-ticks", type=float, default=0.0)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    spec = GRIDS[a.strategy]
    combos = expand(spec)
    print(f"{a.strategy}: {len(combos)} configurations, "
          f"{a.start_year}-{a.end_year}, {a.contracts} MNQ, {a.jobs} workers")

    jobs = [(a.strategy, p, a.contracts, a.stride) for p in combos]
    rows = []
    with ProcessPoolExecutor(
            max_workers=a.jobs, initializer=_init,
            initargs=(a.start_year, a.end_year, a.slippage_ticks,
                      a.stop_extra_slippage_ticks)) as ex:
        for i, r in enumerate(ex.map(_work, jobs, chunksize=4), 1):
            rows.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}")

    df = pd.DataFrame(rows)
    df = df[df["n"] > 0].sort_values("pass_rate", ascending=False)
    out = a.out or f"out/grid_{a.strategy}.csv"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    cols = [c for c in ("ema_period", "signal_bar_minutes", "direction_mode",
                        "stop_atr", "max_hold_minutes", "or_minutes", "stop_mode",
                        "stop_mult", "target_r", "mode", "min_gap_atr",
                        "decide_after_minutes", "stretch_atr", "target_frac",
                        "target_mode", "min_drive_atr", "target_atr", "max_atr_ratio",
                        "n", "total", "sharpe", "max_dd",
                        "mar", "win_rate", "pass_rate", "mll_rate", "timeout_rate",
                        "median_days") if c in df.columns]
    print(f"\ntop 15 by pass rate  ->  {out}")
    print(df[cols].head(15).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
