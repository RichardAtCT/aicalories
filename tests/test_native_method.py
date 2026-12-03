"""CalorieEstimator(method="native"): one LLM call, no USDA stages."""

import asyncio

import pytest

from calorie_estimator.estimator import CalorieEstimator, EstimatorTransientError


def _est(responses, method="native"):
    est = CalorieEstimator(provider="anthropic", api_key="x", method=method)
    calls = []

    async def fake_call_llm(*, system, user_text, image_b64=None, media_type=None):
        calls.append({"system": system, "user": user_text, "image": image_b64})
        return responses[min(len(calls) - 1, len(responses) - 1)]

    async def no_barcode(image):
        return None

    async def boom(*a, **k):
        raise AssertionError("native path must not run pipeline stages")

    est._call_llm = fake_call_llm
    est._stage_0_barcode = no_barcode
    est._stage_1_analyse = boom
    est._stage_1_extract_from_text = boom
    est._stage_2_lookup = boom
    return est, calls


PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32
GOOD = ('{"items": [{"name": "rice", "weight_g": 150, "calories": 195, "protein_g": 4, '
        '"carbs_g": 42, "fat_g": 0.4}, {"name": "chicken", "weight_g": "120", '
        '"calories": 198, "protein_g": 37, "carbs_g": null, "fat_g": 4.3}]}')


def test_native_image_estimate():
    est, calls = _est([GOOD])
    r = asyncio.run(est.estimate(PNG, description="lunch"))
    assert len(calls) == 1 and calls[0]["image"] and "lunch" in calls[0]["user"]
    assert r.total.calories == 393 and r.total_with_hidden.calories == 393
    assert r.total.protein_g == 41 and r.total.carbs_g == 42
    assert [i.source for i in r.items] == ["llm", "llm"] and r.items[1].weight_g == 120


def test_native_text_estimate():
    est, calls = _est([GOOD])
    r = asyncio.run(est.estimate_from_text("rice and chicken"))
    assert calls[0]["image"] is None and r.total.calories == 393


def test_native_retries_unparseable_then_raises():
    est, calls = _est(["not json", GOOD])
    assert asyncio.run(est.estimate(PNG)).total.calories == 393 and len(calls) == 2
    est, calls = _est(["nope", "still nope"])
    with pytest.raises(EstimatorTransientError):
        asyncio.run(est.estimate(PNG))


def test_native_empty_retries_then_warns():
    est, calls = _est(['{"items": []}', '{"items": []}'])
    r = asyncio.run(est.estimate(PNG))
    assert len(calls) == 2 and r.items == [] and r.warnings
    est, calls = _est(['{"items": []}', GOOD])
    assert asyncio.run(est.estimate(PNG)).total.calories == 393


def test_native_accepts_bare_list():
    est, _ = _est(['[{"name": "apple", "weight_g": 150, "calories": 78, "protein_g": 0.4, "carbs_g": 21, "fat_g": 0.3}]'])
    assert asyncio.run(est.estimate(PNG)).total.calories == 78


def test_method_from_env(monkeypatch):
    monkeypatch.setenv("CALORIE_ESTIMATOR_METHOD", "native")
    assert CalorieEstimator(provider="anthropic", api_key="x").method == "native"
    with pytest.raises(ValueError):
        CalorieEstimator(provider="anthropic", api_key="x", method="magic")


def test_anthropic_call_skips_thinking_blocks(monkeypatch):
    import asyncio
    import sys
    import types

    from calorie_estimator import CalorieEstimator

    class Block:
        def __init__(self, type, text=None):
            self.type = type
            if text is not None:
                self.text = text

    class Msgs:
        async def create(self, **kw):
            return types.SimpleNamespace(
                content=[Block("thinking"), Block("text", '{"items": []}')],
                usage=types.SimpleNamespace(input_tokens=10, output_tokens=2))

    fake = types.ModuleType("anthropic")
    fake.AsyncAnthropic = lambda **kw: types.SimpleNamespace(messages=Msgs())
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    est = CalorieEstimator(provider="anthropic", api_key="x")
    out = asyncio.run(est._call_anthropic("s", "u", None, None))
    assert out == '{"items": []}' and est.usage["input_tokens"] == 10


def _est_multi(responses, method="native"):
    est = CalorieEstimator(provider="anthropic", api_key="x", method=method)
    calls = []

    async def fake_call_llm(*, system, user_text, image_b64=None, media_type=None,
                            extra_images=None):
        calls.append({"user": user_text, "image": image_b64, "extra": extra_images})
        return responses[min(len(calls) - 1, len(responses) - 1)]

    async def no_barcode(image):
        return None

    async def boom(*a, **k):
        raise AssertionError("context images must use the native call")

    est._call_llm = fake_call_llm
    est._stage_0_barcode = no_barcode
    est._stage_1_analyse = boom
    est._stage_2_lookup = boom
    return est, calls


JPEG = b"\xff\xd8\xff\xe0" + b"1" * 32


def test_menu_photo_sent_as_context():
    for method in ("native", "pipeline"):
        est, calls = _est_multi([GOOD], method=method)
        r = asyncio.run(est.estimate(PNG, description="dinner", context_images=[JPEG]))
        assert r.total.calories == 393
        (call,) = calls
        assert call["image"] and len(call["extra"]) == 1
        assert call["extra"][0][1] == "image/jpeg"
        assert "sent 2 photos of one meal" in call["user"]
        assert "dinner" in call["user"]


def test_no_context_images_keeps_old_call_and_prompt():
    est, calls = _est_multi([GOOD])
    asyncio.run(est.estimate(PNG))
    assert calls[0]["extra"] is None
    assert calls[0]["user"].startswith("No description was given; use the photo alone.")


def test_anthropic_sends_every_image_in_order(monkeypatch):
    import sys, types

    sent = {}

    class FakeMessages:
        async def create(self, **kw):
            sent.update(kw)
            return types.SimpleNamespace(
                content=[types.SimpleNamespace(type="text", text="{}")], usage=None)

    class FakeClient:
        def __init__(self, **kw):
            self.messages = FakeMessages()

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(AsyncAnthropic=FakeClient))
    est = CalorieEstimator(provider="anthropic", api_key="x")
    asyncio.run(est._call_llm(system="s", user_text="u", image_b64="AAA",
                              media_type="image/png", extra_images=[("BBB", "image/jpeg")]))
    blocks = sent["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["image", "image", "text"]
    assert [b["source"]["data"] for b in blocks[:2]] == ["AAA", "BBB"]


def test_apply_depth_volume():
    from calorie_estimator.estimator import DEPTH_ML_PER_G, DEPTH_WEIGHT, apply_depth_volume
    from calorie_estimator.models import ItemEstimate, MealEstimate, NutrientProfile

    n = NutrientProfile(calories=400, protein_g=20, carbs_g=40, fat_g=15)
    est = MealEstimate(items=[ItemEstimate(name="rice", weight_g=200, nutrients=n, confidence=0.6, source="llm")],
                       total=n, total_with_hidden=n)
    out = apply_depth_volume(est, volume_ml=200 * 2 * DEPTH_ML_PER_G)   # depth says twice as heavy
    f = 2 ** DEPTH_WEIGHT
    assert abs(out.total.calories - 400 * f) < 0.5 and abs(out.items[0].weight_g - 200 * f) < 1
    assert "depth" in out.warnings[-1]
    assert apply_depth_volume(est, 0) is est
