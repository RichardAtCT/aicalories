"""Run a system against an eval dataset and score it.

    python -m evals.run --dataset nutrition5k --provider anthropic \
        --model claude-sonnet-5 --limit 50 --label sonnet5-baseline

Each run writes ``evals/results/<run-id>/``:
  run.json        what was run (system config, dataset, mode, git commit)
  results.jsonl   one row per case: truth, prediction, latency, error
  summary.json    the scores

Re-running with the same ``--out`` resumes: cases already scored are skipped,
so an interrupted or rate-limited run can be picked up where it stopped.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .cases import Case, load_cases
from .metrics import format_summary, score_rows
from .systems import SkipCase, System, build_system

RESULTS_DIR = Path(__file__).parent / "results"

# Errors that mean the account, not the case, failed: stop the run instead of
# recording a failure for every remaining dish. Resuming re-runs them.
_QUOTA_MARKERS = ("hit your", "usage limit", "rate limit", "rate_limit", "quota", "429",
                  "overloaded", "credit balance")


# USD per million tokens (input, output). Unknown models get no cost.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
}


def _usage_cost(system: System, prior: dict | None) -> dict | None:
    est = getattr(system, "estimator", None)
    usage = getattr(est, "usage", None)
    if not usage or not usage.get("calls"):
        return prior
    tot = dict(prior or {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
    keys = ("calls", "input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens")
    for k in keys:
        if usage.get(k) or k in tot:
            tot[k] = tot.get(k, 0) + usage.get(k, 0)
    price = PRICES.get(getattr(est, "model", "") or "")
    if price:
        # Prompt caching: writes cost 1.25x input, reads 0.1x.
        inp = (usage["input_tokens"] + 1.25 * usage.get("cache_write_tokens", 0)
               + 0.1 * usage.get("cache_read_tokens", 0))
        tot["usd"] = round(tot.get("usd", 0.0) + (inp * price[0]
                                                  + usage["output_tokens"] * price[1]) / 1e6, 4)
    else:
        tot["usd"] = None
    return tot


def simulated_description(case: Case, min_grams: float = 5.0) -> str | None:
    """What an eater might type: the dish's ingredient names, no amounts.

    Only for datasets with no real user text (Nutrition5k), to estimate how
    much a description helps. Alphabetical, so order leaks no quantities.
    Ingredients under ``min_grams`` (salt, garnish) are left out.
    """
    ingr = (case.meta or {}).get("ingredients") or []
    names = sorted({i["name"].strip().lower() for i in ingr
                    if i.get("name") and (i.get("grams") or 0) >= min_grams})
    return ", ".join(names) or None


def _is_quota_error(text: str) -> bool:
    t = text.lower()
    return any(m in t for m in _QUOTA_MARKERS)


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
            cwd=Path(__file__).parent, check=True,
        ).stdout.strip()
    except Exception:
        return None


async def _run_case(system: System, case: Case, root: Path, mode: str,
                    sem: asyncio.Semaphore, timeout: float) -> dict:
    row = {"id": case.id, "source": case.source, "truth": case.truth.model_dump(), "tags": case.tags}
    async with sem:
        t0 = time.monotonic()
        try:
            pred = await asyncio.wait_for(system.predict(case, root, mode), timeout)
        except SkipCase as exc:
            row.update(status="skipped", reason=str(exc))
            return row
        except Exception as exc:
            row.update(
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                trace=traceback.format_exc(limit=3),
                latency_s=round(time.monotonic() - t0, 2),
            )
            return row
    row.update(
        status="ok",
        latency_s=round(time.monotonic() - t0, 2),
        prediction={
            "calories": pred.calories, "protein_g": pred.protein_g,
            "carbs_g": pred.carbs_g, "fat_g": pred.fat_g,
        },
        raw=pred.raw,
    )
    if pred.calories <= 0:
        # Still scored (a user would have logged 0), but counted so a run
        # full of "no food detected" answers is visible in the summary.
        row["empty"] = True
    return row


async def run(system: System, dataset: str, mode: str, out: Path, limit: int | None = None,
              concurrency: int = 4, timeout: float = 180.0, include_unverified: bool = False,
              tags: list[str] | None = None, retry_errors: bool = False, quiet: bool = False,
              sim_desc: bool = False) -> dict:
    root, cases = load_cases(dataset, include_unverified=include_unverified)
    if sim_desc:
        cases = [c if c.description else c.model_copy(update={"description": simulated_description(c)})
                 for c in cases]
    if tags:
        cases = [c for c in cases if set(tags) & set(c.tags)]
    if limit:
        cases = cases[:limit]

    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.jsonl"
    done: dict[str, dict] = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if retry_errors and r.get("status") == "error":
                    continue
                done[r["id"]] = r

    meta = {
        "dataset": str(dataset), "mode": mode, "limit": limit,
        "include_unverified": include_unverified, "tags": tags, "sim_desc": sim_desc,
        "system": system.describe(), "git_commit": _git_commit(),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2))

    todo = [c for c in cases if c.id not in done]
    if not quiet:
        print(f"{len(cases)} cases, {len(done)} already done, {len(todo)} to run", file=sys.stderr)

    sem = asyncio.Semaphore(concurrency)
    tasks = [asyncio.create_task(_run_case(system, c, root, mode, sem, timeout)) for c in todo]
    aborted = None
    # Append each row as it lands so a crash or Ctrl-C keeps finished work.
    with results_path.open("a") as f:
        for i, fut in enumerate(asyncio.as_completed(tasks), 1):
            row = await fut
            if row["status"] == "error" and _is_quota_error(row["error"]):
                aborted = row["error"][:200]
                for t in tasks:
                    t.cancel()
                # Keep cases that finished cleanly before the limit hit.
                for r in await asyncio.gather(*tasks, return_exceptions=True):
                    if isinstance(r, dict) and r["id"] not in done and not (
                            r["status"] == "error" and _is_quota_error(r["error"])):
                        done[r["id"]] = r
                        f.write(json.dumps(r) + "\n")
                if not quiet:
                    print(f"Stopping: usage or rate limit ({aborted}). "
                          f"Resume later with --out {out}", file=sys.stderr)
                break
            done[row["id"]] = row
            f.write(json.dumps(row) + "\n")
            f.flush()
            if not quiet:
                msg = row["status"]
                if row["status"] == "ok":
                    msg = (f"{row['prediction']['calories']:.0f} kcal "
                           f"(truth {row['truth']['calories']:.0f})")
                elif row["status"] == "error":
                    msg = row["error"][:120]
                print(f"[{i}/{len(todo)}] {row['id']}: {msg}", file=sys.stderr)

    # Score only the cases in this selection, latest row per id.
    rows = [done[c.id] for c in cases if c.id in done]
    summary = score_rows(rows)
    # Cost adds up across resumes of the same run directory.
    prior = None
    if (out / "summary.json").exists():
        try:
            prior = json.loads((out / "summary.json").read_text()).get("cost")
        except ValueError:
            pass
    cost = _usage_cost(system, prior)
    if cost:
        summary["cost"] = cost
    if aborted:
        summary["aborted"] = aborted
        summary["not_run"] = len(cases) - len(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    # Rewrite results without superseded rows (from --retry-errors).
    with results_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="nutrition5k", help="dataset name under evals/datasets, or a path")
    ap.add_argument("--system", default="pipeline")
    ap.add_argument("--provider", help="calorie_estimator provider (anthropic, claude-code, openai, ...)")
    ap.add_argument("--model")
    ap.add_argument("--no-hidden", action="store_true",
                    help="pipeline: score `total` instead of `total_with_hidden` (hidden calories off)")
    ap.add_argument("--method", choices=["pipeline", "native"],
                    help="pipeline system: CalorieEstimator method (default: its own default)")
    ap.add_argument("--prompt", default="v1", help="native: prompt variant from evals/native_prompts.py")
    ap.add_argument("--scale-hint",
                    help="known sizes passed with every photo, e.g. 'dinner plate 27 cm across'. "
                         "A case's meta.scale_hint overrides it")
    ap.add_argument("--examples", default="nutrition5k-cal",
                    help="fewshot: dataset the worked examples come from")
    ap.add_argument("--n-examples", type=int, default=4, help="fewshot: number of worked examples")
    ap.add_argument("--depth-hint", action="store_true",
                    help="native: pass the depth-sensor food volume (python -m evals.depth first)")
    ap.add_argument("--samples", type=int, default=1,
                    help="native: independent calls per case, median taken")
    ap.add_argument("--no-bias-correction", action="store_true",
                    help="pipeline: turn off the per-category portion multipliers")
    ap.add_argument("--mode", choices=["image", "text", "image+text"], default="image")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sim-desc", action="store_true",
                    help="Nutrition5k: use ingredient names (no amounts) as the eater's text")
    ap.add_argument("--tag", action="append", dest="tags", help="only cases with this tag (repeatable)")
    ap.add_argument("--include-unverified", action="store_true",
                    help="also run own-meal cases not yet marked verified")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=180.0, help="seconds per case")
    ap.add_argument("--label", help="appended to the run id")
    ap.add_argument("--out", type=Path, help="run directory (reuse one to resume)")
    ap.add_argument("--retry-errors", action="store_true", help="when resuming, re-run failed cases")
    args = ap.parse_args(argv)

    system = build_system(args.system, provider=args.provider, model=args.model,
                          use_hidden=not args.no_hidden,
                          bias_correction=not args.no_bias_correction,
                          prompt=args.prompt, method=args.method,
                          samples=args.samples, scale_hint=args.scale_hint,
                          examples=args.examples, n_examples=args.n_examples,
                          depth_hint=args.depth_hint)
    out = args.out
    if out is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        ds = Path(args.dataset).name
        out = RESULTS_DIR / "-".join(x for x in [stamp, ds, args.mode.replace("+", "-"), args.label] if x)

    summary = asyncio.run(run(
        system, args.dataset, args.mode, out, limit=args.limit, concurrency=args.concurrency,
        timeout=args.timeout, include_unverified=args.include_unverified, tags=args.tags,
        retry_errors=args.retry_errors, sim_desc=args.sim_desc,
    ))
    print(format_summary(summary, title=f"{out.name}  {json.dumps(system.describe())}"))
    print(f"\nResults in {out}")


if __name__ == "__main__":
    main()
