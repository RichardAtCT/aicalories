"""Add one of your own meals to an eval dataset (default: my_meals).

    python -m evals.add_meal ~/Downloads/lunch.jpg \
        --kcal 640 --protein 42 --carbs 55 --fat 24 \
        --desc "chicken shawarma plate, half the fries" --tag home --verified

Copies the photo into ``evals/datasets/my_meals/images/`` and appends a case.
Leave off ``--verified`` until you have checked the numbers (weighed or from
the label); unverified meals are skipped unless a run passes
``--include-unverified``. Re-using an id replaces that case.
"""

from __future__ import annotations

import argparse
import re
import shutil
from datetime import date
from pathlib import Path

from .cases import Case, Truth, dataset_dir, load_cases, write_cases


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "meal"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", nargs="?", type=Path, help="meal photo (omit for a text-only case)")
    ap.add_argument("--kcal", type=float, required=True)
    ap.add_argument("--protein", type=float, required=True, help="grams")
    ap.add_argument("--carbs", type=float, required=True, help="grams")
    ap.add_argument("--fat", type=float, required=True, help="grams")
    ap.add_argument("--mass", type=float, help="total grams on the plate, if weighed")
    ap.add_argument("--desc", help="what you'd type to the bot with the photo")
    ap.add_argument("--id", help="case id (default: date + description)")
    ap.add_argument("--tag", action="append", default=[])
    ap.add_argument("--notes", default="", help="how the truth was measured, caveats")
    ap.add_argument("--scale", help="known size in the photo, e.g. 'plate 27 cm across' or "
                                    "'credit card next to the plate'")
    ap.add_argument("--verified", action="store_true")
    ap.add_argument("--dataset", default="my_meals")
    args = ap.parse_args(argv)

    if not args.photo and not args.desc:
        ap.error("give a photo, a --desc, or both")

    root = dataset_dir(args.dataset)
    try:
        _, cases = load_cases(str(root), include_unverified=True)
    except FileNotFoundError:
        cases = []

    case_id = args.id or f"{date.today().isoformat()}-{_slug(args.desc or args.photo.stem)}"
    image_rel = None
    if args.photo:
        if not args.photo.exists():
            ap.error(f"{args.photo} not found")
        dest = root / "images" / f"{case_id}{args.photo.suffix.lower()}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.photo, dest)
        image_rel = f"images/{dest.name}"

    case = Case(
        id=case_id, source=args.dataset, image=image_rel, description=args.desc,
        truth=Truth(calories=args.kcal, protein_g=args.protein, carbs_g=args.carbs,
                    fat_g=args.fat, mass_g=args.mass),
        verified=args.verified, tags=args.tag, notes=args.notes,
        meta={"scale_hint": args.scale} if args.scale else {},
    )
    cases = [c for c in cases if c.id != case_id] + [case]
    write_cases(root, cases)
    state = "verified" if args.verified else "unverified"
    print(f"Saved {case_id} ({state}); {len(cases)} cases in {root / 'cases.jsonl'}")


if __name__ == "__main__":
    main()
