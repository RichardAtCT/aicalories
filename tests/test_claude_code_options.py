"""The claude-code provider must not leave tools on with max_turns=1, and
must allow messages bigger than a base64 photo (both seen in the eval)."""

import asyncio

import claude_agent_sdk

from calorie_estimator.estimator import CalorieEstimator


def test_claude_code_call_disables_tools_and_raises_buffer(monkeypatch):
    seen = {}

    async def fake_query(*, prompt, options):
        seen["options"] = options
        async for _ in prompt:
            pass
        yield claude_agent_sdk.AssistantMessage(
            content=[claude_agent_sdk.TextBlock(text='{"ok": true}')], model="m"
        )

    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)
    est = CalorieEstimator.__new__(CalorieEstimator)
    est.model = "claude-haiku-5-5"
    out = asyncio.run(est._call_claude_code(
        system="s", user_text="u", image_b64="aGk=", media_type="image/png"))
    assert out == '{"ok": true}'
    opts = seen["options"]
    assert opts.max_turns == 1
    assert opts.tools == []
    assert opts.max_buffer_size >= 8 * 1024 * 1024
