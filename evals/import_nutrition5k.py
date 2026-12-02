"""Import a reproducible sample of Nutrition5k as eval cases.

    python -m evals.import_nutrition5k --n 150 --seed 7

Nutrition5k (Google Research, 2021) has ~5,000 cafeteria dishes whose
ingredients were weighed as they were added, giving measured calories and
macros per dish. About 3,500 of them have an overhead RGB photo, which is what
this importer uses. https://github.com/google-research-datasets/Nutrition5k

The dataset's images are not committed to this repo. The importer writes:
  evals/datasets/nutrition5k/cases.jsonl     (git-ignored)
  evals/datasets/nutrition5k/images/*.png    (git-ignored)
  evals/datasets/nutrition5k/manifest.json   (committed: the sampled dish ids,
                                              so everyone scores the same set)

If manifest.json exists it is reused, so a fresh clone imports the same
dishes. Pass --resample to draw a new sample.

For tuning (prompts, calibration), build a separate dev set that never
overlaps the test sample and tune only on that:

    python -m evals.import_nutrition5k --name nutrition5k-dev --n 100 --seed 21
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import random
import sys

import httpx

from .cases import Case, Truth, dataset_dir, write_cases

BASE = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
METADATA = [f"{BASE}/metadata/dish_metadata_cafe1.csv", f"{BASE}/metadata/dish_metadata_cafe2.csv"]
IMAGE = BASE + "/imagery/realsense_overhead/{dish}/rgb.png"

# Sanity filters: the raw metadata has some scale glitches (near-empty plates,
# implausible energy density). Keep dishes a person would plausibly log.
MIN_KCAL, MAX_KCAL = 50.0, 2500.0
MIN_DENSITY, MAX_DENSITY = 0.2, 6.0  # kcal per gram


def parse_metadata(text: str) -> list[dict]:
    """Parse Nutrition5k dish metadata CSV rows.

    Row layout: dish_id, total_calories, total_mass, total_fat, total_carb,
    total_protein, then repeating ingredient groups of
    (ingr_id, name, grams, calories, fat, carb, protein).
    """
    dishes = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 6 or not row[0].startswith("dish_"):
            continue
        try:
            kcal, mass, fat, carb, protein = (float(x) for x in row[1:6])
        except ValueError:
            continue
        ingredients = []
        rest = row[6:]
        for i in range(0, len(rest) - 6, 7):
            try:
                ingredients.append({"name": rest[i + 1], "grams": round(float(rest[i + 2]), 1)})
            except ValueError:
                break
        dishes.append({
            "dish_id": row[0], "calories": kcal, "mass_g": mass,
            "fat_g": fat, "carbs_g": carb, "protein_g": protein, "ingredients": ingredients,
        })
    return dishes


def plausible(d: dict) -> bool:
    if not (MIN_KCAL <= d["calories"] <= MAX_KCAL) or d["mass_g"] <= 0:
        return False
    density = d["calories"] / d["mass_g"]
    if not (MIN_DENSITY <= density <= MAX_DENSITY):
        return False
    # Atwater check: macros should roughly account for the stated energy.
    atwater = 4 * d["protein_g"] + 4 * d["carbs_g"] + 9 * d["fat_g"]
    return 0.7 <= atwater / d["calories"] <= 1.3


def to_case(d: dict) -> Case:
    names = [i["name"] for i in d["ingredients"]]
    return Case(
        id=d["dish_id"],
        source="nutrition5k",
        image=f"images/{d['dish_id']}.png",
        description=None,  # Nutrition5k has no user text; ingredient names kept in meta
        truth=Truth(calories=round(d["calories"], 1), protein_g=round(d["protein_g"], 1),
                    carbs_g=round(d["carbs_g"], 1), fat_g=round(d["fat_g"], 1),
                    mass_g=round(d["mass_g"], 1)),
        verified=True,
        tags=["nutrition5k", "single-ingredient" if len(names) == 1 else "mixed"],
        meta={"ingredients": d["ingredients"]},
    )


async def _fetch_image(client: httpx.AsyncClient, dish: str, dest, sem) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    async with sem:
        r = await client.get(IMAGE.format(dish=dish))
    if r.status_code != 200:
        return False
    dest.write_bytes(r.content)
    return True


async def main_async(n: int, seed: int, resample: bool, name: str = "nutrition5k") -> None:
    root = dataset_dir(name)
    # A second set (e.g. "nutrition5k-dev") for tuning prompts or calibration
    # never overlaps the committed test sample, so tuning can't see test labels.
    test_manifest = dataset_dir("nutrition5k") / "manifest.json"
    exclude: set[str] = set()
    if name != "nutrition5k" and test_manifest.exists():
        exclude = set(json.loads(test_manifest.read_text())["dish_ids"])
    (root / "images").mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"

    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        print("Downloading metadata…", file=sys.stderr)
        dishes: dict[str, dict] = {}
        for url in METADATA:
            r = await client.get(url)
            r.raise_for_status()
            for d in parse_metadata(r.text):
                dishes[d["dish_id"]] = d

        if manifest_path.exists() and not resample:
            manifest = json.loads(manifest_path.read_text())
            wanted = [i for i in manifest["dish_ids"] if i in dishes]
            print(f"Using manifest.json ({len(wanted)} dishes)", file=sys.stderr)
        else:
            pool = sorted(d for d, v in dishes.items() if plausible(v) and d not in exclude)
            random.Random(seed).shuffle(pool)
            wanted, manifest = None, None
            print(f"{len(pool)} of {len(dishes)} dishes pass the sanity filters", file=sys.stderr)

        sem = asyncio.Semaphore(8)
        picked: list[str] = []
        if wanted is not None:
            oks = await asyncio.gather(*(
                _fetch_image(client, d, root / "images" / f"{d}.png", sem) for d in wanted))
            picked = [d for d, ok in zip(wanted, oks) if ok]
        else:
            # Not every dish has an overhead photo: walk the shuffled pool in
            # batches until n dishes with images are found.
            i = 0
            while len(picked) < n and i < len(pool):
                batch = pool[i:i + (n - len(picked)) * 2]
                i += len(batch)
                oks = await asyncio.gather(*(
                    _fetch_image(client, d, root / "images" / f"{d}.png", sem) for d in batch))
                picked += [d for d, ok in zip(batch, oks) if ok][: n - len(picked)]
            manifest = {
                "source": "Nutrition5k realsense_overhead rgb.png",
                "seed": seed, "n": len(picked),
                "filters": {"kcal": [MIN_KCAL, MAX_KCAL], "kcal_per_g": [MIN_DENSITY, MAX_DENSITY],
                            "atwater_ratio": [0.7, 1.3]},
                "dish_ids": picked,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    # Drop photos fetched while searching that didn't make the sample.
    keep = {f"{d}.png" for d in picked}
    for f in (root / "images").glob("*.png"):
        if f.name not in keep:
            f.unlink()

    cases = [to_case(dishes[d]) for d in picked]
    path = write_cases(root, cases)
    print(f"Wrote {len(cases)} cases to {path}", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=150, help="dishes to sample (ignored when reusing manifest)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--resample", action="store_true", help="ignore manifest.json and draw a new sample")
    ap.add_argument("--name", default="nutrition5k",
                    help="dataset folder; any name other than nutrition5k excludes the test sample's dishes")
    args = ap.parse_args(argv)
    asyncio.run(main_async(args.n, args.seed, args.resample, args.name))


if __name__ == "__main__":
    main()
