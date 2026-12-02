"""Tests for the eval harness (no network, no LLM calls)."""

import asyncio
import json
from pathlib import Path

import pytest

from evals import add_meal, systems
from evals.cases import Case, Truth, load_cases, write_cases
from evals.import_nutrition5k import parse_metadata, plausible, to_case
from evals.metrics import score_rows
from evals.run import run
from evals.systems import Prediction, case_inputs, SkipCase


def _case(i, kcal=500.0, image=None, desc=None, verified=True):
    return Case(id=f"c{i}", source="t", image=image, description=desc, verified=verified,
                truth=Truth(calories=kcal, protein_g=30, carbs_g=50, fat_g=20))


def test_parse_metadata_and_filters():
    line = ("dish_1,300.0,200.0,12.0,30.0,18.0,"
            "ingr_1,brown rice,68.0,75.4,0.6,15.6,1.7,"
            "ingr_2,chicken,100.0,165.0,3.6,0.0,31.0\n"
            "not_a_dish,1,2,3,4,5\n")
    [d] = parse_metadata(line)
    assert d["dish_id"] == "dish_1"
    assert d["calories"] == 300.0 and d["fat_g"] == 12.0 and d["carbs_g"] == 30.0 and d["protein_g"] == 18.0
    assert [i["name"] for i in d["ingredients"]] == ["brown rice", "chicken"]
    assert plausible(d)  # 4*18 + 4*30 + 9*12 = 300
    assert not plausible({**d, "calories": 10.0})
    assert not plausible({**d, "fat_g": 60.0})  # macros don't add up to the energy
    c = to_case(d)
    assert c.verified and c.image == "images/dish_1.png" and "mixed" in c.tags


def test_load_cases_skips_unverified_and_rejects_duplicates(tmp_path):
    write_cases(tmp_path, [_case(1), _case(2, verified=False)])
    _, cases = load_cases(str(tmp_path))
    assert [c.id for c in cases] == ["c1"]
    _, cases = load_cases(str(tmp_path), include_unverified=True)
    assert len(cases) == 2
    (tmp_path / "cases.jsonl").write_text(_case(1).model_dump_json() + "\n" + _case(1).model_dump_json())
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(str(tmp_path))


def test_score_rows():
    rows = [
        {"id": "a", "status": "ok", "latency_s": 1.0,
         "truth": {"calories": 500, "protein_g": 30, "carbs_g": 50, "fat_g": 2},
         "prediction": {"calories": 600, "protein_g": 30, "carbs_g": 50, "fat_g": 4}},
        {"id": "b", "status": "ok", "latency_s": 3.0,
         "truth": {"calories": 400, "protein_g": 20, "carbs_g": 40, "fat_g": 10},
         "prediction": {"calories": 360, "protein_g": 20, "carbs_g": 40, "fat_g": 10}},
        {"id": "c", "status": "error"},
    ]
    s = score_rows(rows)
    cal = s["nutrients"]["calories"]
    assert (s["ok"], s["failed"]) == (2, 1)
    assert cal["mae"] == 70.0
    assert cal["mape"] == 15.0          # mean of 20% and 10%
    assert cal["bias_pct"] == 5.0       # +20% and -10%
    assert cal["within_20pct"] == 100.0
    # 2 g fat truth is below the % threshold: counted in MAE only.
    assert s["nutrients"]["fat"]["n_pct"] == 1 and s["nutrients"]["fat"]["mae"] == 1.0
    assert s["latency_s"]["p50"] == 2.0


def test_case_inputs_modes(tmp_path):
    (tmp_path / "x.png").write_bytes(b"img")
    c = _case(1, image="x.png", desc="salad")
    assert case_inputs(c, tmp_path, "image") == (b"img", None)
    assert case_inputs(c, tmp_path, "image+text") == (b"img", "salad")
    with pytest.raises(SkipCase):
        case_inputs(_case(2), tmp_path, "text")
    with pytest.raises(SkipCase):
        case_inputs(_case(3, desc="x"), tmp_path, "image")


class FlakySystem:
    name = "flaky"

    def __init__(self, fail_ids=()):
        self.fail_ids = set(fail_ids)
        self.calls = []

    def describe(self):
        return {"system": self.name}

    async def predict(self, case, root, mode):
        self.calls.append(case.id)
        if case.id in self.fail_ids:
            raise RuntimeError("boom")
        return Prediction(calories=case.truth.calories * 1.1, protein_g=30, carbs_g=50, fat_g=20)


def test_run_writes_results_and_resumes(tmp_path):
    ds = tmp_path / "ds"
    write_cases(ds, [_case(i, desc="meal") for i in range(4)])
    out = tmp_path / "run"

    sys1 = FlakySystem(fail_ids={"c2"})
    s = asyncio.run(run(sys1, str(ds), "text", out, quiet=True))
    assert (s["ok"], s["failed"]) == (3, 1)
    assert s["nutrients"]["calories"]["mape"] == pytest.approx(10.0)
    assert json.loads((out / "run.json").read_text())["system"] == {"system": "flaky"}

    # Resume: nothing re-runs, unless failed cases are retried.
    sys2 = FlakySystem()
    asyncio.run(run(sys2, str(ds), "text", out, quiet=True))
    assert sys2.calls == []
    s = asyncio.run(run(sys2, str(ds), "text", out, quiet=True, retry_errors=True))
    assert sys2.calls == ["c2"] and s["ok"] == 4
    lines = (out / "results.jsonl").read_text().splitlines()
    assert len(lines) == 4  # superseded error row dropped


def test_pipeline_system_uses_total_with_hidden(tmp_path, monkeypatch):
    from calorie_estimator.models import MealEstimate, NutrientProfile

    class FakeEstimator:
        def __init__(self, **kw):
            self.provider = kw.get("provider", "fake")
            self.model = kw.get("model")
            self.seen = None

        async def estimate(self, image, description=None):
            self.seen = ("image", image, description)
            return MealEstimate(total=NutrientProfile(calories=400),
                                total_with_hidden=NutrientProfile(calories=480, protein_g=25))

        async def estimate_from_text(self, description):
            self.seen = ("text", description)
            return MealEstimate(total_with_hidden=NutrientProfile(calories=200))

    import calorie_estimator
    monkeypatch.setattr(calorie_estimator, "CalorieEstimator", FakeEstimator)
    (tmp_path / "m.png").write_bytes(b"img")
    sysm = systems.build_system("pipeline", provider="anthropic", model="m1")
    assert sysm.describe()["model"] == "m1"
    p = asyncio.run(sysm.predict(_case(1, image="m.png", desc="d"), tmp_path, "image+text"))
    assert (p.calories, p.protein_g) == (480, 25)
    assert sysm.estimator.seen == ("image", b"img", "d")
    p = asyncio.run(sysm.predict(_case(2, desc="toast"), tmp_path, "text"))
    assert p.calories == 200 and sysm.estimator.seen == ("text", "toast")
    sysm = systems.build_system("pipeline", use_hidden=False)
    p = asyncio.run(sysm.predict(_case(1, image="m.png"), tmp_path, "image"))
    assert p.calories == 400


def test_add_meal(tmp_path):
    photo = tmp_path / "Lunch.JPG"
    photo.write_bytes(b"jpg")
    ds = tmp_path / "mine"
    add_meal.main([str(photo), "--kcal", "640", "--protein", "42", "--carbs", "55", "--fat", "24",
                   "--desc", "Shawarma plate!", "--id", "m1", "--dataset", str(ds)])
    add_meal.main(["--kcal", "190", "--protein", "3", "--carbs", "22", "--fat", "10",
                   "--desc", "flat white", "--dataset", str(ds), "--verified"])
    _, cases = load_cases(str(ds), include_unverified=True)
    by_id = {c.id: c for c in cases}
    assert by_id["m1"].image == "images/m1.jpg" and not by_id["m1"].verified
    assert (ds / "images" / "m1.jpg").read_bytes() == b"jpg"
    assert sum(c.verified for c in cases) == 1
    # Same id replaces rather than duplicates.
    add_meal.main([str(photo), "--kcal", "600", "--protein", "40", "--carbs", "50", "--fat", "22",
                   "--id", "m1", "--dataset", str(ds), "--verified"])
    _, cases = load_cases(str(ds))
    assert len(cases) == 2 and {c.id: c for c in cases}["m1"].truth.calories == 600


def test_native_system_sums_items(tmp_path, monkeypatch):
    import calorie_estimator

    class FakeEstimator:
        def __init__(self, **kw):
            self.provider, self.model = kw.get("provider", "fake"), kw.get("model")

        async def _call_llm(self, system, user_text, image_b64=None, media_type=None):
            assert "Respond with ONLY this JSON" in system
            assert image_b64 and media_type == "image/png"
            return ('{"items": [{"name": "rice", "calories": 200, "protein_g": 4, "carbs_g": 44, "fat_g": 0.5},'
                    ' {"name": "chicken", "calories": 165, "protein_g": 31, "carbs_g": null, "fat_g": 3.6}]}')

    monkeypatch.setattr(calorie_estimator, "CalorieEstimator", FakeEstimator)
    (tmp_path / "m.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    s = systems.build_system("native", provider="anthropic", model="m")
    p = asyncio.run(s.predict(_case(1, image="m.png"), tmp_path, "image"))
    assert (p.calories, p.protein_g, p.carbs_g, p.fat_g) == (365, 35, 44, 4.1)


def test_pipeline_bias_correction_flag(monkeypatch):
    import calorie_estimator

    class FakeEstimator:
        def __init__(self, **kw):
            self.kw = kw
            self.provider, self.model = "fake", None
            self.apply_bias_correction = kw.get("apply_bias_correction", True)

    monkeypatch.setattr(calorie_estimator, "CalorieEstimator", FakeEstimator)
    s = systems.build_system("pipeline", bias_correction=False)
    assert s.estimator.kw["apply_bias_correction"] is False
    assert s.describe()["bias_correction"] is False


def test_empty_estimates_are_counted(tmp_path):
    class Zero(FlakySystem):
        async def predict(self, case, root, mode):
            return Prediction(calories=0, protein_g=0, carbs_g=0, fat_g=0)

    ds = tmp_path / "ds"
    write_cases(ds, [_case(1, desc="x")])
    s = asyncio.run(run(Zero(), str(ds), "text", tmp_path / "r", quiet=True))
    assert s["ok"] == 1 and s["empty"] == 1


def test_native_prompt_variants():
    from evals.native_prompts import PROMPTS

    for name, text in PROMPTS.items():
        assert '"items"' in text and "weight_g" in text, name
    with pytest.raises(SystemExit):
        systems.build_system("native", prompt="nope")


def test_run_stops_on_usage_limit_and_resumes(tmp_path):
    class Limited(FlakySystem):
        async def predict(self, case, root, mode):
            self.calls.append(case.id)
            if case.id == "c1":
                raise RuntimeError("You've hit your 5-hour limit · resets 12:10pm")
            await asyncio.sleep(0.05)
            return Prediction(calories=500, protein_g=30, carbs_g=50, fat_g=20)

    ds = tmp_path / "ds"
    write_cases(ds, [_case(i, desc="meal") for i in range(6)])
    out = tmp_path / "run"
    s = asyncio.run(run(Limited(), str(ds), "text", out, quiet=True, concurrency=1))
    assert s["aborted"] and s["failed"] == 0
    assert s["ok"] == 1 and s["not_run"] == 5  # c0 done, c1 hit the limit, rest never ran
    # The limit row isn't recorded, so a plain resume picks it up.
    s = asyncio.run(run(FlakySystem(), str(ds), "text", out, quiet=True))
    assert s["ok"] == 6 and "aborted" not in s


def test_shipped_native_prompt_matches_eval_winner():
    from calorie_estimator.prompts import NATIVE_SYSTEM
    from evals.native_prompts import PROMPTS

    assert NATIVE_SYSTEM == PROMPTS["v2"]


def test_native_samples_take_median(tmp_path, monkeypatch):
    import calorie_estimator

    answers = iter([300, 500, 900])

    class FakeEstimator:
        def __init__(self, **kw):
            self.provider, self.model = "fake", None

        async def _call_llm(self, system, user_text, image_b64=None, media_type=None):
            kcal = next(answers)
            return json.dumps({"items": [{"name": "x", "calories": kcal, "protein_g": kcal / 100,
                                          "carbs_g": 1, "fat_g": 1}]})

    monkeypatch.setattr(calorie_estimator, "CalorieEstimator", FakeEstimator)
    (tmp_path / "m.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    s = systems.build_system("native", samples=3)
    p = asyncio.run(s.predict(_case(1, image="m.png"), tmp_path, "image"))
    assert p.calories == 500 and p.protein_g == 5
    assert sorted(p.raw["sample_calories"]) == [300, 500, 900]
    assert s.describe()["samples"] == 3


def test_build_system_with_cli_defaults():
    # run.py passes every system's options; pipeline must ignore native-only ones.
    s = systems.build_system("pipeline", provider="anthropic", model=None, use_hidden=True,
                             bias_correction=True, prompt="v1", method=None, samples=1)
    assert s.describe()["system"] == "pipeline"


def test_run_records_api_cost_across_resumes(tmp_path):
    class Priced(FlakySystem):
        def __init__(self):
            super().__init__()
            self.estimator = type("E", (), {})()
            self.estimator.model = "claude-sonnet-5-5"
            self.estimator.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

        async def predict(self, case, root, mode):
            u = self.estimator.usage
            u["calls"] += 1; u["input_tokens"] += 1000; u["output_tokens"] += 100
            return await super().predict(case, root, mode)

    ds = tmp_path / "ds"
    write_cases(ds, [_case(i, desc="m") for i in range(2)])
    out = tmp_path / "r"
    s = asyncio.run(run(Priced(), str(ds), "text", out, quiet=True, limit=1))
    assert s["cost"]["calls"] == 1 and s["cost"]["usd"] == 0.003  # 1000*2/1e6 + 100*10/1e6
    s = asyncio.run(run(Priced(), str(ds), "text", out, quiet=True))
    assert s["cost"]["calls"] == 2 and s["cost"]["usd"] == 0.006


def test_calibrate_fit_and_apply():
    from evals import calibrate

    rows = [{"status": "ok", "truth": {"calories": 50 + 0.8 * p},
             "prediction": {"calories": p, "protein_g": 10, "carbs_g": 10, "fat_g": 10}}
            for p in range(100, 1100, 50)]
    a, b = calibrate.fit(rows)
    assert a == pytest.approx(50) and b == pytest.approx(0.8)
    [r] = calibrate.apply([rows[-1]], a, b, 0.7, 1.1)  # pred 1050 -> 890
    assert r["prediction"]["calories"] == pytest.approx(890)
    assert r["prediction"]["fat_g"] == pytest.approx(10 * 890 / 1050)
    assert calibrate.factor(50, a, b, 0.7, 1.1) == 1.1  # small snack not pushed past the cap


def test_simulated_description():
    from evals.run import simulated_description

    c = _case(1).model_copy(update={"meta": {"ingredients": [
        {"name": "Salt", "grams": 1.0}, {"name": "rice", "grams": 120}, {"name": "Chicken", "grams": 90},
        {"name": "olive oil", "grams": 8}]}})
    assert simulated_description(c) == "chicken, olive oil, rice"
    assert simulated_description(_case(2)) is None


def test_twostep_system(tmp_path, monkeypatch):
    import calorie_estimator

    class FakeEstimator:
        def __init__(self, **kw):
            self.provider, self.model = "fake", None
            self.calls = []

        async def _call_llm(self, system, user_text, image_b64=None, media_type=None):
            self.calls.append((system[:20], bool(image_b64)))
            if "size the portions" in system:
                return '{"plate_total_g": 300, "items": [{"name": "rice", "weight_g": 200}, {"name": "egg", "weight_g": 50}]}'
            assert '"weight_g": 200' in user_text
            return ('{"items": [{"name": "rice", "weight_g": 200, "calories": 260, "protein_g": 5, "carbs_g": 56, "fat_g": 1},'
                    ' {"name": "egg", "weight_g": 50, "calories": 72, "protein_g": 6, "carbs_g": 0, "fat_g": 5}]}')

    monkeypatch.setattr(calorie_estimator, "CalorieEstimator", FakeEstimator)
    (tmp_path / "m.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    s = systems.build_system("twostep")
    p = asyncio.run(s.predict(_case(1, image="m.png"), tmp_path, "image"))
    assert p.calories == 332 and p.raw["weight_g"] == 250
    assert [img for _, img in s.estimator.calls] == [True, False]  # photo only in step 1


def test_scale_hint_reaches_the_prompt(tmp_path, monkeypatch):
    import calorie_estimator
    from calorie_estimator.prompts import build_native_user_message

    assert "27 cm" in build_native_user_message("pasta", "plate 27 cm across")
    assert "Known sizes" not in build_native_user_message("pasta")

    seen = []

    class FakeEstimator:
        def __init__(self, **kw):
            self.provider, self.model = "fake", None

        async def _call_llm(self, system, user_text, image_b64=None, media_type=None):
            seen.append(user_text)
            return '{"items": []}'

    monkeypatch.setattr(calorie_estimator, "CalorieEstimator", FakeEstimator)
    (tmp_path / "m.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    s = systems.build_system("native", prompt="v2", scale_hint="bowl 15 cm")
    asyncio.run(s.predict(_case(1, image="m.png"), tmp_path, "image"))
    c = _case(2, image="m.png").model_copy(update={"meta": {"scale_hint": "card in shot"}})
    asyncio.run(s.predict(c, tmp_path, "image"))
    assert "bowl 15 cm" in seen[0] and "card in shot" in seen[1]


def test_add_meal_scale(tmp_path):
    ds = tmp_path / "mine"
    add_meal.main(["--kcal", "500", "--protein", "30", "--carbs", "50", "--fat", "20", "--desc", "x",
                   "--id", "s1", "--scale", "plate 27 cm", "--dataset", str(ds)])
    _, [c] = load_cases(str(ds), include_unverified=True)
    assert c.meta == {"scale_hint": "plate 27 cm"}


def test_reference_objects_in_description():
    from calorie_estimator.prompts import build_native_user_message

    msg = build_native_user_message("steak and chips, credit card beside the plate")
    assert "85.6 x 54 mm" in msg
    assert "Known sizes" not in build_native_user_message("carbonara with cardamom tea")
    both = build_native_user_message("rice, coin for scale", "plate 27 cm")
    assert both.index("plate 27 cm") < both.index("coin is about")


def test_fewshot_system(tmp_path, monkeypatch):
    import sys
    import types

    import calorie_estimator

    ex = tmp_path / "ex"
    (ex / "images").mkdir(parents=True)
    cases = []
    for i, mass in enumerate([100, 200, 300, 400, 500, 600]):
        (ex / "images" / f"e{i}.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
        c = _case(i, image=f"images/e{i}.png").model_copy(update={
            "truth": Truth(calories=mass * 1.5, protein_g=10, carbs_g=10, fat_g=10, mass_g=mass),
            "meta": {"ingredients": [{"name": "rice", "grams": mass}]}})
        cases.append(c)
    write_cases(ex, cases)

    sent = []

    class Msgs:
        async def create(self, **kw):
            sent.append(kw)
            return types.SimpleNamespace(
                content=[types.SimpleNamespace(type="text", text='{"items": [{"calories": 400, "weight_g": 250}]}')],
                usage=types.SimpleNamespace(input_tokens=100, output_tokens=20,
                                            cache_creation_input_tokens=0, cache_read_input_tokens=5000))

    fake = types.ModuleType("anthropic")
    fake.AsyncAnthropic = lambda **kw: types.SimpleNamespace(messages=Msgs())
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    s = systems.build_system("fewshot", provider="anthropic", model="claude-sonnet-5-5",
                             examples=str(ex), n_examples=3)
    (tmp_path / "m.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    p = asyncio.run(s.predict(_case(9, image="m.png"), tmp_path, "image"))
    assert p.calories == 400 and p.raw["weight_g"] == 250
    content = sent[0]["messages"][0]["content"]
    texts = [b["text"] for b in content if b["type"] == "text"]
    assert sum(b["type"] == "image" for b in content) == 4  # 3 examples + the meal
    assert any("weighed 100 g" in t for t in texts) and any("weighed 500 g" in t for t in texts)
    assert any("cache_control" in b for b in content)
    assert s.estimator.usage["cache_read_tokens"] == 5000

    from evals.run import _usage_cost
    c = _usage_cost(s, None)
    # 100 in + 0.1*5000 cached = 600 input-equivalent at $2/M, 20 out at $10/M
    assert c["usd"] == round((600 * 2 + 20 * 10) / 1e6, 4)


def test_depth_features_on_synthetic_plate():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    import io

    from PIL import Image

    from evals.depth import depth_features, depth_hint_text

    a = np.full((480, 640), 4100, dtype=np.uint16)          # table at 41 cm (0.1 mm units)
    a[60:420, 140:500] = 3500                                # plate floor 6 cm above it
    a[200:280, 280:360] = 3200                               # 3 cm tall block of food, 80x80 px
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    f = depth_features(buf.getvalue())
    # 80 px at 35 cm with fx 616 is ~4.5 cm, so ~20 cm2 and ~60 ml.
    assert 15 < f["area_cm2"] < 26 and 45 < f["volume_ml"] < 80 and f["height_cm"] == 3.0
    assert "ml" in depth_hint_text(f)


def test_native_depth_hint(tmp_path, monkeypatch):
    import calorie_estimator

    seen = []

    class FakeEstimator:
        def __init__(self, **kw):
            self.provider, self.model = "fake", None

        async def _call_llm(self, system, user_text, image_b64=None, media_type=None):
            seen.append(user_text)
            return '{"items": []}'

    monkeypatch.setattr(calorie_estimator, "CalorieEstimator", FakeEstimator)
    (tmp_path / "m.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    s = systems.build_system("native", prompt="v2", depth_hint=True)
    with pytest.raises(SkipCase):
        asyncio.run(s.predict(_case(1, image="m.png"), tmp_path, "image"))
    c = _case(2, image="m.png").model_copy(update={"meta": {"depth": {
        "volume_ml": 310, "area_cm2": 150, "height_cm": 3.2}}})
    asyncio.run(s.predict(c, tmp_path, "image"))
    assert "about 310 ml" in seen[-1]


def test_depth_blend_fit():
    from evals import depth_blend

    rows = []
    for i, (w, true_w) in enumerate([(200, 300), (300, 300), (400, 300), (150, 450), (500, 250)] * 4):
        rows.append({"id": f"c{i}", "status": "ok", "_w": w, "_vol": true_w * 1.2,
                     "truth": {"calories": true_w * 1.5, "protein_g": 10, "carbs_g": 10, "fat_g": 10},
                     "prediction": {"calories": w * 1.5, "protein_g": 10, "carbs_g": 10, "fat_g": 10}})
    k, a = depth_blend.fit(rows)
    assert abs(k - 1.2) < 0.06 and a > 0.9   # depth is exact here, so trust it fully
    assert score_rows(depth_blend.apply(rows, k, a))["nutrients"]["calories"]["mae"] < 5
