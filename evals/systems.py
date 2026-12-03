"""Systems under test.

A *system* turns a case's inputs (photo and/or description) into a predicted
meal total. The eval compares systems, so the current 4-stage pipeline is just
one entry here. To try another design (for example a single native-vision call
with structured output), add a class with the same ``predict`` signature and
register it in ``SYSTEMS``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from .cases import Case

Mode = Literal["image", "text", "image+text"]


@dataclass
class Prediction:
    calories: float
    protein_g: float
    carbs_g: float
    fat_g: float
    raw: dict = field(default_factory=dict)  # anything worth keeping for debugging


class System(Protocol):
    name: str

    def describe(self) -> dict: ...

    async def predict(self, case: Case, root: Path, mode: Mode) -> Prediction: ...


def case_inputs(case: Case, root: Path, mode: Mode) -> tuple[bytes | None, str | None]:
    """Resolve what a system is allowed to see for this mode."""
    image = None
    description = None
    if mode in ("image", "image+text"):
        if not case.image:
            raise SkipCase("case has no image")
        image = (root / case.image).read_bytes()
    if mode in ("text", "image+text"):
        description = case.description
        if mode == "text" and not description:
            raise SkipCase("case has no description")
    return image, description


class SkipCase(Exception):
    """The case can't be run in this mode; recorded as skipped, not failed."""


class PipelineSystem:
    """The calorie_estimator 4-stage pipeline, as MacroAgent uses it.

    Scores ``total_with_hidden`` because that is what MacroAgent logs.
    """

    name = "pipeline"

    def __init__(self, provider: str | None = None, model: str | None = None,
                 use_hidden: bool = True, bias_correction: bool = True,
                 method: str | None = None, scale_hint: str | None = None, **_ignored):
        # _ignored: CLI options meant for other systems (--prompt, --samples).
        from calorie_estimator import CalorieEstimator

        opts: dict = {"apply_bias_correction": bias_correction}
        if method:
            opts["method"] = method
        if scale_hint:
            opts["scale_hint"] = scale_hint
        if provider:
            opts["provider"] = provider
        if model:
            opts["model"] = model
        self.estimator = CalorieEstimator(**opts)
        self.use_hidden = use_hidden
        self.bias_correction = bias_correction

    def describe(self) -> dict:
        return {
            "system": self.name,
            "provider": self.estimator.provider,
            "model": getattr(self.estimator, "model", None),
            "use_hidden": self.use_hidden,
            "bias_correction": self.bias_correction,
            "method": getattr(self.estimator, "method", None),
        }

    async def predict(self, case: Case, root: Path, mode: Mode) -> Prediction:
        image, description = case_inputs(case, root, mode)
        if image is not None:
            est = await self.estimator.estimate(image=image, description=description)
        else:
            est = await self.estimator.estimate_from_text(description or "")
        t = est.total_with_hidden if self.use_hidden else est.total
        return Prediction(
            calories=t.calories,
            protein_g=t.protein_g,
            carbs_g=t.carbs_g,
            fat_g=t.fat_g,
            raw={
                "items": [i.model_dump(mode="json") for i in est.items],
                "hidden": [h.model_dump(mode="json") for h in est.hidden_calories],
                "confidence": est.overall_confidence,
                "warnings": est.warnings,
            },
        )


class NativeSystem:
    """One model call that reads the photo and estimates totals directly.

    No USDA lookup, no bias correction, no hidden-calorie heuristics: the
    "simpler design" to compare against the 4-stage pipeline. Reuses
    CalorieEstimator only for its provider plumbing (``_call_llm``).
    """

    name = "native"

    def __init__(self, provider: str | None = None, model: str | None = None,
                 prompt: str = "v1", samples: int = 1, scale_hint: str | None = None,
                 depth_hint: bool = False, **_ignored):
        from calorie_estimator import CalorieEstimator

        from .native_prompts import PROMPTS

        if prompt not in PROMPTS:
            raise SystemExit(f"Unknown prompt {prompt!r}. Known: {', '.join(PROMPTS)}")
        self.prompt_name, self.system_prompt = prompt, PROMPTS[prompt]
        self.samples = max(1, samples or 1)
        self.scale_hint = scale_hint
        self.depth_hint = depth_hint
        opts = {}
        if provider:
            opts["provider"] = provider
        if model:
            opts["model"] = model
        self.estimator = CalorieEstimator(**opts)

    def describe(self) -> dict:
        return {"system": self.name, "provider": self.estimator.provider,
                "model": getattr(self.estimator, "model", None), "prompt": self.prompt_name,
                "samples": self.samples, "scale_hint": self.scale_hint,
                "depth_hint": self.depth_hint}

    async def predict(self, case: Case, root: Path, mode: Mode) -> Prediction:
        import asyncio
        import base64
        import statistics

        from calorie_estimator.estimator import _detect_media_type, _parse_json

        from calorie_estimator.prompts import build_native_user_message

        image, description = case_inputs(case, root, mode)
        hint = (case.meta or {}).get("scale_hint") or self.scale_hint
        user = build_native_user_message(description, hint)
        if self.depth_hint:
            from .depth import depth_hint_text

            depth = (case.meta or {}).get("depth")
            if not depth:
                raise SkipCase("no depth measurement (run python -m evals.depth)")
            user += "\n" + depth_hint_text(depth)
        b64 = base64.b64encode(image).decode() if image else None
        media = _detect_media_type(image) if image else None

        async def one() -> tuple[dict, list]:
            text = await self.estimator._call_llm(
                system=self.system_prompt, user_text=user, image_b64=b64, media_type=media)
            items = _parse_json(text).get("items") or []
            tot = {k: float(sum(float(i.get(k) or 0) for i in items))
                   for k in ("calories", "protein_g", "carbs_g", "fat_g")}
            return tot, items

        # Several independent answers, median per nutrient: cuts the
        # sample-to-sample noise in portion judgements.
        runs = await asyncio.gather(*(one() for _ in range(self.samples)))
        totals = [t for t, _ in runs]
        med = {k: statistics.median(t[k] for t in totals) for k in totals[0]}
        raw = {"items": runs[0][1]}
        if self.samples > 1:
            raw["sample_calories"] = [t["calories"] for t in totals]
        return Prediction(**med, raw=raw)


class TwoStepSystem(NativeSystem):
    """Call 1 sizes portions from the photo; call 2 (text only) adds nutrition."""

    name = "twostep"

    def __init__(self, provider: str | None = None, model: str | None = None, **_ignored):
        super().__init__(provider=provider, model=model, prompt="v2")
        self.prompt_name = "weigh+nutrients"

    async def predict(self, case: Case, root: Path, mode: Mode) -> Prediction:
        import base64
        import json as _json

        from calorie_estimator.estimator import _detect_media_type, _parse_json

        from .native_prompts import NUTRIENTS_FOR_WEIGHTS, WEIGH

        image, description = case_inputs(case, root, mode)
        user = (f"The eater says: {description}" if description
                else "No description was given; use the photo alone.")
        b64 = base64.b64encode(image).decode() if image else None
        media = _detect_media_type(image) if image else None
        sized = _parse_json(await self.estimator._call_llm(
            system=WEIGH, user_text=user, image_b64=b64, media_type=media))
        portions = [{"name": i.get("name"), "weight_g": i.get("weight_g"),
                     "how_prepared": i.get("how_prepared", "")}
                    for i in (sized.get("items") or [])]
        if not portions:
            return Prediction(0, 0, 0, 0, raw={"sized": sized})
        text = await self.estimator._call_llm(
            system=NUTRIENTS_FOR_WEIGHTS, user_text=_json.dumps({"items": portions}),
            image_b64=None, media_type=None)
        items = _parse_json(text).get("items") or []

        def tot(key: str) -> float:
            return float(sum(float(i.get(key) or 0) for i in items))

        weight = float(sum(float(p.get("weight_g") or 0) for p in portions))
        return Prediction(
            calories=tot("calories"), protein_g=tot("protein_g"),
            carbs_g=tot("carbs_g"), fat_g=tot("fat_g"),
            raw={"items": items, "weight_g": weight, "plate_total_g": sized.get("plate_total_g")},
        )


class FewShotSystem(NativeSystem):
    """Native v2 plus worked examples: photos of dishes with known weights.

    Portion size is nearly all of the error, so the model is shown what
    known amounts look like before judging the case. Examples come from a
    separate dataset (default ``nutrition5k-cal``), picked at spread-out
    total weights, and are identical for every case so prompt caching makes
    them cheap. Anthropic provider only (needs several images per call).
    """

    name = "fewshot"

    def __init__(self, provider: str | None = None, model: str | None = None,
                 examples: str = "nutrition5k-cal", n_examples: int = 4,
                 scale_hint: str | None = None, **_ignored):
        super().__init__(provider=provider, model=model, prompt="v2", scale_hint=scale_hint)
        self.examples_dataset, self.n_examples = examples, n_examples
        self._examples: list[dict] | None = None

    def describe(self) -> dict:
        return {**super().describe(), "system": self.name,
                "examples": self.examples_dataset, "n_examples": self.n_examples}

    def example_cases(self) -> list[tuple[Path, Case]]:
        from .cases import load_cases

        root, cases = load_cases(self.examples_dataset)
        cases = sorted((c for c in cases if c.image and c.truth.mass_g),
                       key=lambda c: c.truth.mass_g)
        n = min(self.n_examples, len(cases))
        # Spread across the weight range: 10th..90th percentile.
        idx = [round((0.1 + 0.8 * i / max(1, n - 1)) * (len(cases) - 1)) for i in range(n)]
        return [(root, cases[i]) for i in idx]

    @staticmethod
    def example_text(k: int, case: Case) -> str:
        ingr = (case.meta or {}).get("ingredients") or []
        parts = ", ".join(f"{i['name']} {i['grams']:.0f} g" for i in ingr if (i.get("grams") or 0) >= 5)
        t = case.truth
        return (f"Example {k}: this plate weighed {t.mass_g:.0f} g in total ({parts}) and "
                f"contained {t.calories:.0f} kcal, {t.protein_g:.0f} g protein, "
                f"{t.carbs_g:.0f} g carbs, {t.fat_g:.0f} g fat.")

    def _example_blocks(self) -> list[dict]:
        import base64

        from calorie_estimator.estimator import _detect_media_type

        if self._examples is None:
            blocks: list[dict] = [{"type": "text", "text": (
                "Before the meal to estimate, here are photos of other meals with their "
                "measured weights, taken the same way. Use them to calibrate how much "
                "food a given amount on the plate really is.")}]
            for k, (root, c) in enumerate(self.example_cases(), 1):
                img = (root / c.image).read_bytes()
                blocks.append({"type": "image", "source": {
                    "type": "base64", "media_type": _detect_media_type(img),
                    "data": base64.b64encode(img).decode()}})
                blocks.append({"type": "text", "text": self.example_text(k, c)})
            blocks[-1]["cache_control"] = {"type": "ephemeral"}
            self._examples = blocks
        return self._examples

    async def predict(self, case: Case, root: Path, mode: Mode) -> Prediction:
        import base64

        import anthropic

        from calorie_estimator.estimator import _detect_media_type, _parse_json
        from calorie_estimator.prompts import build_native_user_message

        if self.estimator.provider != "anthropic":
            raise SystemExit("fewshot needs --provider anthropic")
        image, description = case_inputs(case, root, mode)
        hint = (case.meta or {}).get("scale_hint") or self.scale_hint
        content = list(self._example_blocks())
        content.append({"type": "text", "text": "Now the meal to estimate:"})
        if image:
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": _detect_media_type(image),
                "data": base64.b64encode(image).decode()}})
        content.append({"type": "text", "text": build_native_user_message(description, hint)})
        client = anthropic.AsyncAnthropic(api_key=self.estimator.api_key)
        msg = await client.messages.create(
            model=self.estimator.model, max_tokens=4096, system=self.system_prompt,
            messages=[{"role": "user", "content": content}])
        u, usage = msg.usage, self.estimator.usage
        usage["calls"] += 1
        usage["input_tokens"] += u.input_tokens or 0
        usage["output_tokens"] += u.output_tokens or 0
        usage["cache_write_tokens"] = usage.get("cache_write_tokens", 0) + (
            getattr(u, "cache_creation_input_tokens", 0) or 0)
        usage["cache_read_tokens"] = usage.get("cache_read_tokens", 0) + (
            getattr(u, "cache_read_input_tokens", 0) or 0)
        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
        items = _parse_json(text).get("items") or []

        def tot(key: str) -> float:
            return float(sum(float(i.get(key) or 0) for i in items))

        return Prediction(calories=tot("calories"), protein_g=tot("protein_g"),
                          carbs_g=tot("carbs_g"), fat_g=tot("fat_g"),
                          raw={"items": items, "weight_g": tot("weight_g")})


class MeanBaselineSystem:
    """Predicts the same average meal for every case, without looking at it.

    A floor: any real estimator has to beat this to be adding information.
    Also handy for checking the harness end to end with no API calls.
    Defaults are the means of the 3,419 plausible Nutrition5k dishes that are
    NOT in the committed sample, so the baseline never sees the test labels.
    """

    name = "mean-baseline"

    def __init__(self, calories: float = 268.0, protein_g: float = 18.6,
                 carbs_g: float = 20.4, fat_g: float = 13.0, **_ignored):
        self.values = dict(calories=calories, protein_g=protein_g, carbs_g=carbs_g, fat_g=fat_g)

    def describe(self) -> dict:
        return {"system": self.name, **self.values}

    async def predict(self, case: Case, root: Path, mode: Mode) -> Prediction:
        case_inputs(case, root, mode)  # same skip rules as a real system
        return Prediction(**self.values)


SYSTEMS: dict[str, type] = {
    "pipeline": PipelineSystem,
    "native": NativeSystem,
    "twostep": TwoStepSystem,
    "fewshot": FewShotSystem,
    "mean-baseline": MeanBaselineSystem,
}


def build_system(name: str, **kwargs) -> System:
    try:
        cls = SYSTEMS[name]
    except KeyError:
        raise SystemExit(f"Unknown system {name!r}. Known: {', '.join(SYSTEMS)}")
    return cls(**kwargs)
