"""Run, dry-run, or replay the live strategy.

    uv run python scripts/run_live.py --replay            # prove live == backtest
    uv run python scripts/run_live.py --dry-run           # today, no orders sent
    uv run python scripts/run_live.py --live              # actually trade

Credentials come from the environment, never from a file in the repo:

    export TOPSTEPX_USERNAME=...
    export TOPSTEPX_API_KEY=...

Topstep requires that orders originate from your own machine. Do not run this
on a VPS or any remote host.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live.runner import LiveConfig, Runner, compute_signal  # noqa: E402
from live.session_live import add_indicators, decorate  # noqa: E402
from live.topstepx import TopstepXClient, TopstepXConfig  # noqa: E402
from orb.config import CostModel  # noqa: E402
from orb.data import load_raw  # noqa: E402
from orb.engine import run_backtest, trades_frame  # noqa: E402
from orb.strategies import build  # noqa: E402


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S")


# --------------------------------------------------------------------------
# replay: the live signal path, driven over history, compared to the backtest
# --------------------------------------------------------------------------
def replay(args) -> int:
    """Drive the live code path over historical bars and diff it against the
    backtest.

    This is the test that matters. It recomputes EMA and ATR with the live
    functions (rather than reading the vendor's columns), rebuilds a session
    the way the bot does, and asks the same strategy object for a signal. Any
    divergence between what was measured and what will be traded shows up here
    as a mismatched row.
    """
    cfg = LiveConfig(contracts=args.contracts)
    _, d5 = load_raw()

    # Deliberately drop the vendor's indicator columns: the point is to prove
    # the live computation reproduces them.
    raw = d5[["ts", "open", "high", "low", "close", "volume"]].copy()
    m5 = add_indicators(decorate(raw))

    y0, y1 = args.start_year, args.end_year
    m5 = m5[(m5["year"] >= y0) & (m5["year"] <= y1)]

    strat = build("ema_open", ema_period=cfg.ema_period,
                  signal_bar_minutes=cfg.signal_bar_minutes,
                  direction_mode=cfg.direction_mode, stop_atr=cfg.stop_atr,
                  max_hold_minutes=cfg.max_hold_minutes)

    from orb.data import DataConfig, build_sessions
    d1, d5b = load_raw()
    sessions = build_sessions(d1, d5b, DataConfig(start_year=y0, end_year=y1))
    bt = trades_frame(run_backtest(sessions, strat, CostModel(), 1))
    bt["date"] = pd.to_datetime(bt["date"], utc=True).dt.tz_localize(None).dt.normalize()
    bt = bt.set_index("date")

    print(f"replaying {y0}-{y1}: {len(sessions)} sessions, {len(bt)} backtest trades")

    rows, mismatches = [], []
    for s in sessions:
        day = pd.Timestamp(s.date).tz_localize(None).normalize() \
            if pd.Timestamp(s.date).tzinfo else pd.Timestamp(s.date).normalize()
        sig, n_bars, _ = compute_signal(m5, day, cfg)
        expected = bt.loc[day] if day in bt.index else None

        if sig is None and expected is None:
            continue
        if sig is None or expected is None:
            mismatches.append((day, "signal" if sig is not None else "backtest", None))
            continue

        same_dir = int(sig.direction) == int(expected["direction"])
        same_entry = abs(float(sig.entry_price) - float(expected["entry_price"])) < 1e-9
        risk = abs(sig.entry_price - sig.stop_price)
        same_risk = abs(risk - float(expected["risk_points"])) < 1e-6
        rows.append(dict(date=day, dir_ok=same_dir, entry_ok=same_entry,
                         risk_ok=same_risk))
        if not (same_dir and same_entry and same_risk):
            mismatches.append((day, "field",
                               dict(live_dir=sig.direction, bt_dir=int(expected["direction"]),
                                    live_entry=sig.entry_price,
                                    bt_entry=float(expected["entry_price"]),
                                    live_risk=risk, bt_risk=float(expected["risk_points"]))))

    df = pd.DataFrame(rows)
    print(f"\ncompared {len(df)} days")
    if len(df):
        print(f"  direction matches : {int(df.dir_ok.sum()):,} / {len(df):,}")
        print(f"  entry matches     : {int(df.entry_ok.sum()):,} / {len(df):,}")
        print(f"  stop distance     : {int(df.risk_ok.sum()):,} / {len(df):,}")
    print(f"  mismatches        : {len(mismatches)}")
    for day, kind, detail in mismatches[:10]:
        print(f"    {day.date()} {kind} {detail if detail else ''}")

    ok = not mismatches and len(df) > 0
    print("\n" + ("PASS - the live signal path reproduces the backtest exactly"
                  if ok else "FAIL - live and backtest disagree, see above"))
    return 0 if ok else 1


# --------------------------------------------------------------------------
def trade(args) -> int:
    user = os.environ.get("TOPSTEPX_USERNAME", "")
    key = os.environ.get("TOPSTEPX_API_KEY", "")
    if not user or not key:
        print("set TOPSTEPX_USERNAME and TOPSTEPX_API_KEY in the environment")
        return 2

    if args.live:
        print("\n  LIVE MODE - this will send real orders to a real account.")
        print("  Topstep requires orders to originate from your own machine;")
        print("  do not run this on a VPS or remote host.")
        print("  API automation is NOT permitted on a Live Funded Account.\n")
        if input('  type "trade live" to continue: ').strip() != "trade live":
            print("aborted")
            return 1

    client = TopstepXClient(TopstepXConfig(username=user, api_key=key))
    cfg = LiveConfig(contracts=args.contracts, symbol_root=args.symbol,
                     state_path=args.state, audit_path=args.audit)

    accounts = client.accounts(True)
    if not accounts:
        print("no active accounts on this API key")
        return 1
    if args.account_id:
        cfg.account_id = args.account_id
    else:
        if len(accounts) > 1:
            print("multiple accounts; pass --account-id:")
            for a in accounts:
                print(f"  {a.get('id')}  {a.get('name')}  balance {a.get('balance')}")
            return 1
        cfg.account_id = int(accounts[0]["id"])
    cfg.contract_id = args.contract_id or client.find_contract_id(args.symbol)

    print(f"account {cfg.account_id}  contract {cfg.contract_id}  "
          f"size {cfg.contracts}  mode {'LIVE' if args.live else 'DRY RUN'}")

    runner = Runner(client, cfg, live=args.live)
    print(f"state: {runner.state.summary(cfg.rules)}")

    decision = runner.run_once()
    if decision.allowed:
        runner.manage_until_exit()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", action="store_true",
                      help="drive the live path over history and diff vs the backtest")
    mode.add_argument("--dry-run", action="store_true",
                      help="today's signal and guardrails, but send no orders")
    mode.add_argument("--live", action="store_true", help="send real orders")

    ap.add_argument("--contracts", type=int, default=2)
    ap.add_argument("--symbol", default="MNQ")
    ap.add_argument("--contract-id", default=None)
    ap.add_argument("--account-id", type=int, default=None)
    ap.add_argument("--state", default="out/live_state.json")
    ap.add_argument("--audit", default="out/live_audit.jsonl")
    ap.add_argument("--start-year", type=int, default=2016)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    setup_logging(args.verbose)
    return replay(args) if args.replay else trade(args)


if __name__ == "__main__":
    raise SystemExit(main())
