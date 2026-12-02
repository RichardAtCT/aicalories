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
                 use_hidden: bool = True, bias_correction: bool = True, **kwargs):
        from calorie_estimator import CalorieEstimator

        opts = {k: v for k, v in kwargs.items() if v is not None}
        opts["apply_bias_correction"] = bias_correction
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


NATIVE_SYSTEM = """\
You estimate the nutrition of a meal from a photo and/or the eater's description.

List every distinct food or drink. For each, judge its portion from visual cues \
(plate and cutlery size, item proportions) and from the description, then \
estimate its weight in grams and its calories, protein, carbohydrate and fat \
for that weight, using your knowledge of typical nutrition values. Count \
cooking fats and sauces you can see or that the description mentions; do not \
add fat that there is no sign of. Do not inflate portions to be safe: give \
your single best estimate.

Respond with ONLY this JSON, no prose:
{"items": [{"name": "...", "weight_g": 0, "calories": 0, "protein_g": 0, \
"carbs_g": 0, "fat_g": 0}]}"""


class NativeSystem:
    """One model call that reads the photo and estimates totals directly.

    No USDA lookup, no bias correction, no hidden-calorie heuristics: the
    "simpler design" to compare against the 4-stage pipeline. Reuses
    CalorieEstimator only for its provider plumbing (``_call_llm``).
    """

    name = "native"

    def __init__(self, provider: str | None = None, model: str | None = None, **_ignored):
        from calorie_estimator import CalorieEstimator

        opts = {}
        if provider:
            opts["provider"] = provider
        if model:
            opts["model"] = model
        self.estimator = CalorieEstimator(**opts)

    def describe(self) -> dict:
        return {"system": self.name, "provider": self.estimator.provider,
                "model": getattr(self.estimator, "model", None)}

    async def predict(self, case: Case, root: Path, mode: Mode) -> Prediction:
        import base64

        from calorie_estimator.estimator import _detect_media_type, _parse_json

        image, description = case_inputs(case, root, mode)
        user = (f"The eater says: {description}" if description
                else "No description was given; use the photo alone.")
        b64 = base64.b64encode(image).decode() if image else None
        media = _detect_media_type(image) if image else None
        text = await self.estimator._call_llm(
            system=NATIVE_SYSTEM, user_text=user, image_b64=b64, media_type=media)
        items = _parse_json(text).get("items") or []

        def tot(key: str) -> float:
            return float(sum(float(i.get(key) or 0) for i in items))

        return Prediction(
            calories=tot("calories"), protein_g=tot("protein_g"),
            carbs_g=tot("carbs_g"), fat_g=tot("fat_g"),
            raw={"items": items},
        )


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
    "mean-baseline": MeanBaselineSystem,
}


def build_system(name: str, **kwargs) -> System:
    try:
        cls = SYSTEMS[name]
    except KeyError:
        raise SystemExit(f"Unknown system {name!r}. Known: {', '.join(SYSTEMS)}")
    return cls(**kwargs)
