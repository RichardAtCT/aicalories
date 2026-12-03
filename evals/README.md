# Estimator evals

Measures how close the estimator's meal totals are to what was actually eaten,
so model, prompt and pipeline changes can be judged on numbers instead of
impressions.

```
evals/
  cases.py              case format (cases.jsonl, one meal per line)
  systems.py            systems under test: "pipeline" (calorie_estimator), "mean-baseline"
  run.py                run a system over a dataset, write results + scores
  report.py             show one run, compare runs, list worst misses
  metrics.py            scoring
  import_nutrition5k.py build the Nutrition5k sample
  add_meal.py           add one of your own meals
  datasets/
    nutrition5k/manifest.json      committed: the 150 sampled dish ids
    my_meals/cases.example.jsonl   committed: format reference
  results/              run output (git-ignored)
```

Everything under `datasets/*/images/`, `datasets/*/cases.jsonl` and `results/`
is git-ignored: this repo is public, Nutrition5k photos aren't ours to
redistribute, and your own meal photos are personal. Keep your `my_meals`
folder backed up somewhere else.

## Setup

Needs Python 3.11+ (macOS's system `python3` may be 3.10, and its old pip
then fails with a misleading "editable mode requires setup.py" error):

```bash
python3.11 -m venv .venv && .venv/bin/pip install -U pip
.venv/bin/pip install -e .             # from the repo root
python -m evals.import_nutrition5k     # ~60 MB of photos, a few seconds
```

The importer reuses `datasets/nutrition5k/manifest.json`, so every clone scores
the same 150 dishes. `--resample --n 300 --seed 11` draws a different sample
(and rewrites the manifest).

## Running

```bash
# Floor to beat: predicts the same average meal every time. No API calls.
python -m evals.run --system mean-baseline --label baseline

# The current pipeline. Provider/model are passed to CalorieEstimator;
# leave them off to use its defaults (claude-code via your OAuth login).
python -m evals.run --provider anthropic --model claude-sonnet-5 --label sonnet5
python -m evals.run --provider claude-code --model claude-haiku-4-5 --limit 20 --label haiku-smoke

# Compare runs on the cases they all completed
python -m evals.report evals/results/<run-a> evals/results/<run-b>
python -m evals.report evals/results/<run> --worst 10
```

```bash
# One-call designs. `native` uses a prompt variant from native_prompts.py;
# `--method native` runs CalorieEstimator's built-in native method (the real
# code path MacroAgent would use).
python -m evals.run --system native --prompt v2 --provider claude-code --model claude-sonnet-5-5
python -m evals.run --method native --provider claude-code --model claude-sonnet-5-5

# Pipeline ablations
python -m evals.run --no-bias-correction --no-hidden --label plain
```

Useful flags: `--limit N` (first N cases), `--concurrency 4`, `--mode image|text|image+text`,
`--tag mixed`, `--out <dir>` to resume an interrupted run, `--retry-errors` to
re-run only the failures when resuming.

Each pipeline case makes several LLM calls (vision, then USDA disambiguation)
plus USDA API calls, so start with `--limit 20` and check the cost on your
provider's console before running the full 150.

## What the scores mean

Scored on `total_with_hidden` (what MacroAgent logs) unless `--no-hidden`.

| Column | Meaning |
| --- | --- |
| MAE | Mean absolute error, kcal or grams |
| MAPE | Mean absolute % error. Only cases with at least 50 kcal / 5 g of that nutrient count, so tiny values don't dominate |
| medAPE | Median absolute % error: the typical miss, less swayed by a few disasters |
| bias | Mean signed % error. Negative = under-estimates on average |
| ≤20% | Share of cases within 20% of the truth |

Mean baseline on the 150-dish sample, for reference: calories MAE 152 kcal,
median error 40%, 26% of cases within 20%. Its averages come from Nutrition5k
dishes outside the sample, so it never sees the test labels. A useful
estimator should beat it by a wide margin.

`report` comparisons only score cases every run completed. When failure
rates are high that set gets small and skews towards easy dishes, so fix
failures before trusting a comparison.

## Results so far (Dec 2026)

Calories, photo only (`--mode image`). Runs on `--provider anthropic` record
their token cost in `summary.json`; prefer that over `claude-code`, which bills
your Claude plan.


| System | Test (50 dishes) MAE | Dev (100 dishes) MAE / medAPE / bias |
| --- | --- | --- |
| mean-baseline | 177 | 155 / 44% / −12% |
| pipeline, Haiku 5.5 | 268 | — |
| native v1, Haiku 5.5 | 179 | 163 / 46% / +35% |
| native v1, Sonnet 5.5 | 141 | 127 / 36% / +15% |
| **native v2, Sonnet 5.5** (shipped default) | 142 | **119 / 33% / +5%** |
| native v2, Opus 5.5 | — | 120 / 40% / +15% |

- One native call beats the USDA pipeline by a wide margin; the pipeline's
  portion multipliers and hidden calories push it far over.
- Prompt wording stopped mattering after v2: v1, v2 and v4 tie on test.
  v3 (count servings) was worst. Opus 5.5 is no better than Sonnet 5.5 and
  ~1.5x slower; Haiku 5.5 is behind on every prompt.
- On a larger 300-dish set (`nutrition5k-cal`, API key, $2.37) native v2
  Sonnet 5.5 scored 94 kcal MAE with +5% bias, so the default is barely biased.
- Neither a fitted calibration (`evals.calibrate`) nor the median of 3 samples
  (`--samples 3`) helped on data they weren't tuned on. The 3 samples rarely
  disagree (median spread 1.13x), so the error is systematic, not noise.
- A description helps Sonnet (`--mode image+text --sim-desc`, ingredient names
  without amounts): 300 dishes 94 -> 90 kcal, test 142 -> 117. Text alone is
  far worse (225 on test, +63% bias). Haiku 5.5 doesn't catch up with text
  (145 -> 153). Prompt v5 (give every named component a full portion) fixed
  some big salads but inflated everything else: dev 104 -> 116, test 117 -> 142.
- Error pattern that remains: big plates under, small plates over (the model
  pulls guesses towards a typical meal). No prompt rule, calibration or
  sampling fixed it without hurting the rest.
- Where the error comes from: predicted kcal per gram matches the truth
  (median ratio 1.00-1.01 in every run), so almost all of the error is portion
  weight. Small dishes are weighed 20-25% heavy, big ones 6-19% light. A
  two-step design (`--system twostep`: size portions from the photo, then
  nutrition from the weights) weighed slightly better but added weight across
  the board: dev 108 vs 104, test 122 vs 117. Any amount the eater gives
  ("200 g chicken", "half the rice") goes straight at the real error source.
- Depth (a stand-in for phone LiDAR, `evals.depth` on Nutrition5k's depth
  images): as a prompt hint the model barely uses it. Used directly instead,
  pulling the model's portion weight part-way to the depth-measured weight
  (`evals.depth_blend`, fitted on 300 dishes: 1.3 ml/g, weight 0.45) cut
  held-out calorie MAE: test 117 -> 91 kcal (within 20%: 28% -> 50%), dev
  104 -> 91. Shipped as `estimate(..., depth_volume_ml=...)`.
- Remaining big misses are salads with hidden calories (dressing, avocado,
  meat under leaves). The likely next gains are the eater's text
  (`--mode image+text` on your own meals) or averaging 2-3 samples, not
  prompt wording.

## Adding your own meals

```bash
python -m evals.add_meal ~/Downloads/lunch.jpg \
  --kcal 640 --protein 42 --carbs 55 --fat 24 --mass 480 \
  --desc "chicken shawarma plate, half the fries" \
  --tag home --tag regional --notes "weighed, oil from recipe"
```

Add `--scale "plate 27 cm across"` (or "credit card beside the plate") when the
photo has something of known size; it is passed to the estimator as a scale
reference. `run --scale-hint "..."` applies one hint to every case instead,
which is how to test the `CALORIE_ESTIMATOR_SCALE_HINT` setting.

New meals are **unverified** until you re-run the command with the same `--id`
and `--verified`, or set `"verified": true` in `datasets/my_meals/cases.jsonl`.
Runs skip unverified meals unless given `--include-unverified`. A photo is
optional; text-only meals run with `--mode text`.

```bash
python -m evals.run --dataset my_meals --mode image+text --label mine
```

`--desc` matters: it is what you'd actually type to the bot, and it's the
estimator's biggest accuracy lever, so run your meals both as `image` and
`image+text` to see how much it helps.

## Adding a system

To test another design (for example one native-vision call with structured
output, no USDA stage), add a class to `systems.py` with `name`, `describe()`
and `async predict(case, root, mode) -> Prediction`, register it in `SYSTEMS`,
then `python -m evals.run --system <name>`. Use `case_inputs()` so every system
sees the same inputs for a mode.

## Nutrition5k caveats

- US cafeteria food, shot from a fixed overhead camera on a scale: easier
  framing than a phone photo, and no regional dishes.
- No user text, so it tests the photo-only path. Ingredient names are kept in
  each case's `meta` for debugging, never shown to the system.
- Sanity filters drop implausible rows (under 50 kcal, odd energy density,
  macros that don't add up to the stated calories): 3,569 of 5,006 dishes pass.
- Source: [google-research-datasets/Nutrition5k](https://github.com/google-research-datasets/Nutrition5k).
  Check its licence before using the photos for anything beyond private evaluation.
