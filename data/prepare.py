"""Merge the Databento exports into a cached, validated dataset.

Run once before anything else::

    uv run python data/prepare.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orb.data import DEFAULT_DATA_DIR, check_integrity, load_raw  # noqa: E402


def main() -> int:
    print(f"reading from {DEFAULT_DATA_DIR}")
    d1, d5 = load_raw(use_cache=False)
    rep = check_integrity(d1, d5)

    print(f"\n1m rows : {rep['rows_1m']:,}  (README match: {rep['rows_1m_match_readme']})")
    print(f"5m rows : {rep['rows_5m']:,}  (README match: {rep['rows_5m_match_readme']})")
    print(f"monotonic ts     : 1m={rep['ts_1m_monotonic']}  5m={rep['ts_5m_monotonic']}")
    print(f"duplicate ts     : 1m={rep['ts_1m_duplicates']}  5m={rep['ts_5m_duplicates']}")
    print(f"RTH sessions     : {rep['sessions_total']:,}")
    print(f"opening at 09:30 : {rep['sessions_opening_0930']:,} "
          f"(missing: {rep['sessions_missing_0930']})")

    print("\nmedian 1m bars per calendar day, by year (1380 = fully populated):")
    for y, n in sorted(rep["median_bars_per_day_by_year"].items()):
        flag = "  <-- sparse, excluded from the study" if n < 1000 else ""
        print(f"  {y}  {n:7.0f}{flag}")

    problems = []
    if not rep["rows_1m_match_readme"]:
        problems.append("1m row count does not match the README")
    if not rep["rows_5m_match_readme"]:
        problems.append("5m row count does not match the README")
    if rep["sessions_missing_0930"]:
        problems.append(f"{rep['sessions_missing_0930']} sessions lack a 09:30 ET bar")
    if rep["ts_1m_duplicates"] or rep["ts_5m_duplicates"]:
        problems.append("duplicate timestamps present")

    if problems:
        print("\nINTEGRITY PROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nall integrity checks passed; cache written to data/cache/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
