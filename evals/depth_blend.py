"""Rescale a run's predictions to a depth-measured weight. No API calls.

    python -m evals.depth_blend <fit-run> <test-run> [<test-run> ...]

Each predicted meal is scaled by (W / w) where w is the model's total item
weight and W = w^(1-a) * (volume_ml / k)^a blends it with the weight implied
by the depth volume. k (ml per g) and a (0 = ignore depth, 1 = trust depth)
are fitted on the fit run to minimise calorie MAE, then applied unchanged to
the test runs. Needs runs whose cases have meta.depth (python -m evals.depth)
and whose raw items carry weight_g (native systems).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cases import load_cases
from .metrics import format_summary, score_rows

KEYS = ("calories", "protein_g", "carbs_g", "fat_g")


def _rows(run: Path) -> list[dict]:
    meta = json.loads((run / "run.json").read_text())
    _, cases = load_cases(meta["dataset"], include_unverified=True)
    depth = {c.id: (c.meta or {}).get("depth") for c in cases}
    out = []
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        items = (r.get("raw") or {}).get("items") or []
        w = sum(float(i.get("weight_g") or 0) for i in items)
        d = depth.get(r["id"])
        if r.get("status") == "ok" and w > 0 and d and d.get("volume_ml", 0) > 0:
            out.append({**r, "_w": w, "_vol": d["volume_ml"]})
    return out


def apply(rows: list[dict], k: float, a: float) -> list[dict]:
    res = []
    for r in rows:
        W = r["_w"] ** (1 - a) * (r["_vol"] / k) ** a
        f = W / r["_w"]
        res.append({**r, "prediction": {x: r["prediction"][x] * f for x in KEYS}})
    return res


def fit(rows: list[dict]) -> tuple[float, float]:
    best = None
    for k in [0.6 + 0.05 * i for i in range(25)]:        # 0.6 .. 1.8 ml/g
        for a in [0.05 * i for i in range(21)]:          # 0 .. 1
            mae = score_rows(apply(rows, k, a))["nutrients"]["calories"]["mae"]
            if best is None or mae < best[0]:
                best = (mae, k, a)
    return best[1], best[2]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit_run", type=Path)
    ap.add_argument("test_runs", type=Path, nargs="+")
    args = ap.parse_args(argv)
    fit_rows = _rows(args.fit_run)
    k, a = fit(fit_rows)
    print(f"fitted on {args.fit_run.name} ({len(fit_rows)} cases): k = {k:.2f} ml/g, a = {a:.2f}\n")
    for run in [args.fit_run, *args.test_runs]:
        rows = _rows(run)
        print(format_summary(score_rows(rows), title=f"{run.name}  model only ({len(rows)} cases)"))
        print(format_summary(score_rows(apply(rows, k, a)), title=f"{run.name}  depth-blended"))
        print()


if __name__ == "__main__":
    main()
