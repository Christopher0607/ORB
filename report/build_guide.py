"""Assemble the Topstep setup runbook.

    uv run python report/build_guide.py
"""
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent


def main() -> int:
    parts = [(HERE / "guide_head.html").read_text(),
             (HERE / "guide_body.html").read_text()]
    out = ROOT / "out" / "guide.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
