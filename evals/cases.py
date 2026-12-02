"""Eval case format: one JSON object per line in ``<dataset>/cases.jsonl``.

A case is one meal with known ("ground truth") nutrition. The image path is
relative to the dataset directory so a dataset folder can be moved as a unit.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

DATASETS_DIR = Path(__file__).parent / "datasets"


class Truth(BaseModel):
    """What was actually eaten. Grams of macros, kcal for energy."""

    calories: float
    protein_g: float
    carbs_g: float
    fat_g: float
    mass_g: float | None = None


class Case(BaseModel):
    id: str
    source: str  # e.g. "nutrition5k", "my_meals"
    truth: Truth
    image: str | None = None  # path relative to the dataset dir
    description: str | None = None  # what the user would type alongside
    # Own meals start unverified; flip to true once the weights are checked.
    # Imported datasets with measured truth are verified on import.
    verified: bool = False
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    meta: dict = Field(default_factory=dict)


def dataset_dir(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.is_dir():
        return p
    return DATASETS_DIR / name_or_path


def load_cases(dataset: str, include_unverified: bool = False) -> tuple[Path, list[Case]]:
    root = dataset_dir(dataset)
    path = root / "cases.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"No cases at {path}. For nutrition5k run "
            "`python -m evals.import_nutrition5k` first."
        )
    cases: list[Case] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            case = Case.model_validate_json(line)
        except Exception as exc:  # surface the line number, not just pydantic's error
            raise ValueError(f"{path}:{lineno}: {exc}") from exc
        if case.id in seen:
            raise ValueError(f"{path}:{lineno}: duplicate case id {case.id!r}")
        seen.add(case.id)
        if case.verified or include_unverified:
            cases.append(case)
    return root, cases


def write_cases(root: Path, cases: list[Case]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "cases.jsonl"
    with path.open("w") as f:
        for c in cases:
            f.write(json.dumps(c.model_dump(exclude_defaults=False), ensure_ascii=False) + "\n")
    return path
