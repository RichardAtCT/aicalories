"""Fit a calorie calibration on one run and score it on another.

    python -m evals.calibrate evals/results/<fit-run> evals/results/<test-run>

Fits truth = a + b * pred (least squares on calories) on the fit run, scales
every nutrient of each test prediction by the same factor (so macros stay
consistent), clamps the factor to [--min, --max], and prints the scores
before and after. No API calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import format_summary, score_rows

KEYS = ("calories", "protein_g", "carbs_g", "fat_g")


def load_ok(run: Path) -> list[dict]:
    rows = [json.loads(l) for l in (run / "results.jsonl").read_text().splitlines() if l.strip()]
    return rows


def fit(rows: list[dict]) -> tuple[float, float]:
    pts = [(r["prediction"]["calories"], r["truth"]["calories"])
           for r in rows if r.get("status") == "ok" and r["prediction"]["calories"] > 0]
    n = len(pts)
    if n < 10:
        raise SystemExit(f"only {n} usable rows to fit on")
    mx = sum(p for p, _ in pts) / n
    my = sum(t for _, t in pts) / n
    sxx = sum((p - mx) ** 2 for p, _ in pts)
    sxy = sum((p - mx) * (t - my) for p, t in pts)
    b = sxy / sxx
    return my - b * mx, b


def factor(pred_kcal: float, a: float, b: float, lo: float, hi: float) -> float:
    if pred_kcal <= 0:
        return 1.0
    return min(hi, max(lo, (a + b * pred_kcal) / pred_kcal))


def apply(rows: list[dict], a: float, b: float, lo: float, hi: float) -> list[dict]:
    out = []
    for r in rows:
        if r.get("status") == "ok":
            f = factor(r["prediction"]["calories"], a, b, lo, hi)
            r = {**r, "prediction": {k: r["prediction"][k] * f for k in KEYS}}
        out.append(r)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit_run", type=Path)
    ap.add_argument("test_runs", type=Path, nargs="+")
    ap.add_argument("--min", type=float, default=0.7, help="smallest allowed scale factor")
    ap.add_argument("--max", type=float, default=1.1, help="largest allowed scale factor")
    args = ap.parse_args(argv)

    a, b = fit(load_ok(args.fit_run))
    print(f"fit on {args.fit_run.name}: truth = {a:.1f} + {b:.3f} * pred  "
          f"(factor clamped to {args.min}-{args.max})\n")
    for run in args.test_runs:
        rows = load_ok(run)
        print(format_summary(score_rows(rows), title=f"{run.name}  raw"))
        print(format_summary(score_rows(apply(rows, a, b, args.min, args.max)),
                             title=f"{run.name}  calibrated"))
        print()


if __name__ == "__main__":
    main()
