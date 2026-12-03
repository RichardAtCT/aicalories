# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AI Calories is a Python library that estimates calories and macronutrients from food photos. By default it makes one native vision call that returns per-item nutrition (`method="native"`, Sonnet 5.5, prompt `NATIVE_SYSTEM`), which scored best on the evals. The older 4-stage pipeline (`method="pipeline"` or `CALORIE_ESTIMATOR_METHOD=pipeline`) is still available: Visual Analysis (LLM vision) → USDA Database Lookup → LLM Disambiguation → Deterministic Calculation. The key insight is using LLMs for perception/reasoning but the USDA database for actual nutrition values.

## Setup

```bash
pip install anthropic httpx pydantic
```

Required env vars:
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export USDA_API_KEY="..."  # free at https://fdc.nal.usda.gov/api-key-signup
```

## Running

```python
from calorie_estimator import CalorieEstimator
estimator = CalorieEstimator()
result = await estimator.estimate(image=image_bytes, description="optional text")
```

Tests live under `tests/` (pytest). Accuracy evals live in `evals/` (see `evals/README.md`): `python -m evals.import_nutrition5k` builds a 150-dish Nutrition5k sample, `python -m evals.run` scores a provider/model against it, `python -m evals.report` compares runs, and `python -m evals.add_meal` adds your own weighed meals. Run an eval before and after any model, prompt or pipeline change. Code lives in the `calorie_estimator/` package; the root-level `prompts.py`/`estimator.py`/`models.py`/`usda.py`/`corrections.py` are unused duplicates from the initial commit — do not edit them.

## Architecture

- **estimator.py** — `CalorieEstimator` class orchestrating the 4-stage pipeline. Supports three providers (`claude-code` default via OAuth, `anthropic`, `openai`) and JSON parsing from LLM outputs.
- **models.py** — Pydantic v2 models: `FoodItem`, `VisualAnalysis`, `USDACandidate`, `FoodMatch`, `NutrientProfile` (supports arithmetic), `MealEstimate` (has `format_summary()`).
- **prompts.py** — System/user prompts for Stage 1 (chain-of-thought visual analysis), Stage 3 (disambiguation against USDA candidates), and `TEXT_EXTRACTION_SYSTEM` for the text-only Stage 1. Also has `FALLBACK_SYSTEM` used by both single-pass fallbacks: image path when the USDA API is down (`_fallback_estimate`) and text path when Stage 2 returns no candidates (`_fallback_estimate_from_text`).
- **usda.py** — Async `USDAClient` using `httpx`. Searches FDC v1 API, prefers Survey (FNDDS) data types. Falls back to bundled `common_foods.json`.
- **corrections.py** — Per-category weight bias multipliers (e.g., grains +15%, sauces +30%) and hidden calorie heuristics (cooking oil, butter, dressing).
- **telegram_bot.py** — Example Telegram bot integration.

## Key Design Decisions

- Async-first (`async/await` throughout, `httpx.AsyncClient`)
- Two LLM passes: perception first, then disambiguation against real DB entries
- Low temperature (0.1) for deterministic outputs
- Graceful degradation: if Stage 2 returns no candidates (text path) or the USDA API fails (image path), falls back to a single-pass LLM estimate. The fallback prepends `"LLM-estimated nutrition (item not in USDA data) — less precise"` to `warnings`, caps `overall_confidence` at 0.6, and never returns a fully empty `MealEstimate` for a reasonable description (so callers don't have to invent their own clarifier).
- Defensive enum coercion: `_normalize_enums` maps `FoodCategory` singulars and synonyms (`beverage` → `beverages`, `veg` → `vegetables`, unknown → `other`) so the LLM occasionally returning the singular form doesn't silently void Stage 1 via Pydantic validation failure.
- Context photos: `estimate(image, context_images=[...])` takes extra photos that describe the meal rather than show it (menu entry, recipe card, nutrition label). They go into the native call after the main photo, with `CONTEXT_IMAGES_NOTE` in the user message telling the model the photos may come in any order, not to double count, to read a menu or label like a caption and to prefer stated calories/macros. With context images the native call is used even when `method="pipeline"`. `NATIVE_SYSTEM` is unchanged, so the photo-only eval path is unaffected.
- `NutrientProfile` supports `+` operator and `.scale()` for aggregation
