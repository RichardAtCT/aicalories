"""Scoring: how far predicted totals are from the truth.

Percentage errors are only computed where the true value is big enough for a
percentage to mean something (a 3 g fat dish predicted at 6 g is "100% off"
but nutritionally trivial). Absolute errors are always computed.
"""

from __future__ import annotations

import statistics

NUTRIENTS = {
    # key: (truth/prediction field, unit, minimum truth for % metrics)
    "calories": ("calories", "kcal", 50.0),
    "protein": ("protein_g", "g", 5.0),
    "carbs": ("carbs_g", "g", 5.0),
    "fat": ("fat_g", "g", 5.0),
}

WITHIN_PCT = 20.0  # "close enough" band for the hit-rate metric


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def score_rows(rows: list[dict]) -> dict:
    """Summarise run rows (as written to results.jsonl)."""
    ok = [r for r in rows if r.get("status") == "ok"]
    summary: dict = {
        "cases": len(rows),
        "ok": len(ok),
        "failed": sum(1 for r in rows if r.get("status") == "error"),
        "skipped": sum(1 for r in rows if r.get("status") == "skipped"),
        "empty": sum(1 for r in ok if r.get("empty")),
        "nutrients": {},
    }
    lat = [r["latency_s"] for r in ok if r.get("latency_s") is not None]
    if lat:
        summary["latency_s"] = {"p50": round(_pct(lat, 0.5), 2), "p90": round(_pct(lat, 0.9), 2)}

    for key, (field, unit, min_truth) in NUTRIENTS.items():
        abs_err, ape, signed_pct = [], [], []
        for r in ok:
            t = r["truth"][field]
            p = r["prediction"][field]
            abs_err.append(abs(p - t))
            if t >= min_truth:
                ape.append(abs(p - t) / t * 100)
                signed_pct.append((p - t) / t * 100)
        if not abs_err:
            continue
        summary["nutrients"][key] = {
            "unit": unit,
            "mae": round(statistics.fmean(abs_err), 1),
            "n_pct": len(ape),
            "mape": round(statistics.fmean(ape), 1) if ape else None,
            "median_ape": round(statistics.median(ape), 1) if ape else None,
            # Positive = over-estimates on average, negative = under-estimates.
            "bias_pct": round(statistics.fmean(signed_pct), 1) if signed_pct else None,
            f"within_{int(WITHIN_PCT)}pct": (
                round(sum(1 for e in ape if e <= WITHIN_PCT) / len(ape) * 100, 1) if ape else None
            ),
        }
    return summary


def format_summary(summary: dict, title: str = "") -> str:
    lines = []
    if title:
        lines.append(title)
    lines.append(
        f"cases {summary['cases']}  ok {summary['ok']}  failed {summary['failed']}  "
        f"skipped {summary['skipped']}  empty(0 kcal) {summary.get('empty', 0)}"
        + (f"  latency p50 {summary['latency_s']['p50']}s p90 {summary['latency_s']['p90']}s"
           if "latency_s" in summary else "")
    )
    if summary.get("cost"):
        c = summary["cost"]
        usd = "unknown price" if c.get("usd") is None else f"${c['usd']:.2f}"
        lines.append(f"cost {usd}  ({c['calls']} calls, {c['input_tokens']:,} in / "
                     f"{c['output_tokens']:,} out tokens)")
    if summary.get("aborted"):
        lines.append(f"STOPPED EARLY on a usage/rate limit, {summary['not_run']} cases not run: "
                     f"{summary['aborted']}")
    hdr = f"{'':10}{'MAE':>10}{'MAPE':>8}{'medAPE':>8}{'bias':>8}{'≤20%':>8}{'n':>5}"
    lines.append(hdr)
    for key, m in summary["nutrients"].items():
        def f(v, suffix="%"):
            return "—" if v is None else f"{v:.1f}{suffix}"
        lines.append(
            f"{key:10}{m['mae']:>7.1f} {m['unit']:<3}{f(m['mape']):>7} {f(m['median_ape']):>7} "
            f"{f(m['bias_pct']):>7} {f(m['within_20pct']):>7}{m['n_pct']:>5}"
        )
    return "\n".join(lines)
