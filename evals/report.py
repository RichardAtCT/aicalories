"""Show or compare eval runs.

    python -m evals.report evals/results/<run>            # one run
    python -m evals.report evals/results/<a> evals/results/<b>   # side by side
    python -m evals.report evals/results/<run> --worst 10  # biggest calorie misses

Comparisons score only the cases every run completed, so a run with more
failures can't look better by dropping its hardest cases.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import format_summary, score_rows


def load_run(path: Path) -> tuple[dict, list[dict]]:
    meta = json.loads((path / "run.json").read_text()) if (path / "run.json").exists() else {}
    rows = [json.loads(l) for l in (path / "results.jsonl").read_text().splitlines() if l.strip()]
    return meta, rows


def _label(path: Path, meta: dict) -> str:
    s = meta.get("system", {})
    return f"{path.name}  [{s.get('system')} {s.get('provider') or ''} {s.get('model') or ''}]".strip()


def compare(paths: list[Path]) -> str:
    runs = [(p, *load_run(p)) for p in paths]
    common = set.intersection(*({r["id"] for r in rows if r.get("status") == "ok"} for _, _, rows in runs))
    out = [f"Comparing on {len(common)} cases every run scored\n"]
    for p, meta, rows in runs:
        failed = sum(1 for r in rows if r.get("status") == "error")
        s = score_rows([r for r in rows if r["id"] in common])
        out.append(format_summary(s, title=f"{_label(p, meta)}   (failed overall: {failed})"))
        out.append("")
    return "\n".join(out)


def worst(path: Path, n: int) -> str:
    _, rows = load_run(path)
    ok = [r for r in rows if r.get("status") == "ok"]
    ok.sort(key=lambda r: abs(r["prediction"]["calories"] - r["truth"]["calories"]), reverse=True)
    lines = [f"{'case':28}{'truth':>8}{'pred':>8}{'diff':>8}  items"]
    for r in ok[:n]:
        t, p = r["truth"]["calories"], r["prediction"]["calories"]
        items = ", ".join(i.get("name", "?") for i in r.get("raw", {}).get("items", []))[:70]
        lines.append(f"{r['id']:28}{t:>8.0f}{p:>8.0f}{p - t:>+8.0f}  {items}")
    errs = [r for r in rows if r.get("status") == "error"]
    if errs:
        lines.append(f"\n{len(errs)} failed, e.g. {errs[0]['id']}: {errs[0]['error'][:150]}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--worst", type=int, metavar="N", help="list the N biggest calorie misses")
    args = ap.parse_args(argv)
    if args.worst:
        for p in args.runs:
            print(worst(p, args.worst))
        return
    if len(args.runs) == 1:
        meta, rows = load_run(args.runs[0])
        print(format_summary(score_rows(rows), title=_label(args.runs[0], meta)))
    else:
        print(compare(args.runs))


if __name__ == "__main__":
    main()
