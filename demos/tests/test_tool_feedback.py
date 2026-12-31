"""Check data flow from native tool calls to private, spoken notifications."""
import asyncio
from datetime import date
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from demos.model.daily_link import connect
from harness.agents.api import APIProfile
from harness.examples.replay import DemoTokenizer, block
from harness.tools.polish import ToolPolishError


class ToolFeedback(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, name, *, fail=False):
        source = AsyncMock()
        source.rates.return_value = ("2026-12-29", {"USD": 1, "CNY": 7})
        source.holidays.return_value = {}
        today = date(2026, 12, 29)
        expected = "按2026年12月29日的参考汇率，100美元约合700元人民币。"
        profile = APIProfile(name, name + "-test", "placeholder-test")
        tokenizer = DemoTokenizer()
        outputs = asyncio.Queue()
        with (
            patch("harness.tools.daily.queries.configured_source", return_value=source),
            patch("harness.tools.daily.queries.china_today", return_value=today),
            patch("harness.tools.daily.queries._spoken_amount", side_effect=AssertionError),
            patch("harness.agents.api.TextAPIAgent.polish_text", autospec=True) as polish,
            patch("harness.agents.codex.CodexAgentProvider.run", side_effect=AssertionError),
            patch("httpx.AsyncClient.send", side_effect=AssertionError),
        ):
            if fail:
                polish.side_effect = ToolPolishError("private diagnostic")
            else:
                polish.return_value = expected
            async with connect(SimpleNamespace(harness_data=None), tokenizer, agent=name,
                               api_profile=profile) as link:
                async def step(index, raw, request_id=None):
                    feedback = await link.before(index, bytes(16000), None)
                    calls = [{"request_id": request_id}] if request_id else []
                    chunk = SimpleNamespace(token_ids=tokenizer.encode(raw), calls=calls)
                    result = await link.after(index, {"native": chunk}, outputs)
                    return feedback, result

                call = block("get_exchange_rate", {"amount": 100, "from_currency": "USD",
                                                    "to_currency": "CNY"})
                await step(0, "<|speak|>" + call + "<|chunk_eos|>", "fx")
                await asyncio.sleep(0)
                polish.assert_not_called()
                _, work = await step(1, "<|speak|><|turn_eos|><|chunk_eos|>")
                await step(2, "<|listen|>")
                await link.session.wait_ready()
                feedback, _ = await step(3, "<|listen|>")
                result = link.session.work(work.work_id)["tool_calls"][0]
                data = result["data"]
                self.assertEqual(data["converted"], "700")
                self.assertNotIn("text", data)
                polish.assert_awaited_once()
                active, prompt, lang = polish.await_args.args
                self.assertEqual(active.provider_name, name)
                self.assertIn("converted", prompt)
                self.assertNotIn("placeholder-test", prompt)
                self.assertNotIn(expected, prompt)
                message = "后台播报系统有问题，请排查" if fail else expected
                self.assertEqual(feedback, "<backend>" + message + "</backend>")
                self.assertEqual(outputs.get_nowait(), dict(
                    type="tool_result", call_id="fx", status="failed" if fail else "completed",
                    text=message))
                self.assertTrue(outputs.empty())
                self.assertFalse(link.pending)

    async def test_selected_api_presents_structured_results(self):
        for name in ("gemini", "deepseek"):
            with self.subTest(provider=name):
                await self.exercise(name)

    async def test_polish_failure_never_injects_json_or_success(self):
        await self.exercise("deepseek", fail=True)
