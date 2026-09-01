"""Assemble the HTML report from its parts plus the generated data.

    uv run python scripts/run_propsim.py ...   # produces out/*.csv first
    uv run python report/build.py
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent


def main() -> int:
    data = json.load(open(ROOT / "out" / "report_data.json"))
    parts = [
        (HERE / "head.html").read_text(),
        (HERE / "body1.html").read_text(),
        (HERE / "body_wr.html").read_text(),
        (HERE / "body2.html").read_text(),
        "<script>window.__DATA__ = "
        + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";</script>",
        "<script>\n" + (HERE / "script.js").read_text() + "\n</script>",
    ]
    out = ROOT / "out" / "report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
