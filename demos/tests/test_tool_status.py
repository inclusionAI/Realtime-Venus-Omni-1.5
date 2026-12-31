"""Replay sampled tool calls through the Harness and the Web Demo event mapper."""
import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from demos.model.daily_link import _tool_status, connect
from harness.agents.api import APIProfile
from harness.agents.contracts import AgentResult
from harness.examples.replay import DemoTokenizer, Replay, block


class ToolStatus(unittest.IsolatedAsyncioTestCase):
    async def delegate(self, name, task):
        tokenizer = DemoTokenizer()
        profile = APIProfile(name, name + "-test", "test-only")
        outputs = asyncio.Queue()
        async with connect(SimpleNamespace(), tokenizer, agent=name, api_profile=profile) as link:
            async def step(index, text="<|listen|>", calls=()):
                feedback = await link.before(index, bytes(16000), None)
                chunk = SimpleNamespace(token_ids=tokenizer.encode(text), calls=calls)
                output = await link.after(index, {"native": chunk}, outputs)
                return feedback, output

            call = block("ask_backend", {"task": task})
            _, output = await step(0, "<|speak|>" + call + "<|turn_eos|><|chunk_eos|>",
                                   [{"request_id": "task"}])
            await step(1)
            await link.session.wait_ready(2)
            feedback, _ = await step(2)
            event = outputs.get_nowait()
            self.assertFalse(link.pending)
            self.assertTrue(outputs.empty())
            self.assertEqual(event["type"], "tool_result")
            self.assertEqual(event["call_id"], "task")
            self.assertEqual(feedback, "<backend>" + event["text"] + "</backend>")
            return link.session.work(output.work_id), event

    async def test_text_only_visual_request_incomplete_without_external_call(self):
        for name in ("gemini", "deepseek"):
            with self.subTest(provider=name), patch("httpx.AsyncClient.send") as send:
                work, event = await self.delegate(name, "根据当前画面整理表格")
                send.assert_not_awaited()
                self.assertEqual(work["outcome"], "partial")
                self.assertEqual(work["incomplete_reason"], "unsupported_input")
                self.assertEqual(event["status"], "incomplete")
                self.assertEqual(event["text"], "当前 API 只支持文本，无法查看文件或画面。")

    async def test_blocked_work_progress_and_followup(self):
        tokenizer = DemoTokenizer()
        profile = APIProfile("gemini", "gemini-test", "test-only")
        async with connect(SimpleNamespace(), tokenizer, agent="gemini", api_profile=profile) as link:
            replay = Replay(link.session, tokenizer)
            with patch("harness.agents.api.TextAPIAgent._ask", return_value="完成。") as ask:
                blocked = await replay.turn([block("ask_backend", {"task": "根据当前画面整理表格"})])
                status = await replay.turn([block("ask_backend", {"task": "查询刚刚任务的进度"})])
                self.assertEqual(status.text, blocked.text)
                ask.assert_not_awaited()
                await replay.turn([block("ask_backend", {"task": "继续上一个任务，写一份说明"})])
                ask.assert_awaited_once()
                self.assertIsNone(ask.await_args.args[-1])

    async def test_partial_preserved_with_or_without_unresolved_items(self):
        for unresolved, suffix in [
            ((), ""), ((" ", ""), ""), ((" ", " 明细缺失 "), " 尚未完成：明细缺失")
        ]:
            result = AgentResult("partial", "已生成汇总。", unresolved=unresolved)
            with self.subTest(items=unresolved), patch("harness.agents.api.TextAPIAgent.run",
                                                      return_value=result):
                work, event = await self.delegate("deepseek", "整理表格")
                self.assertEqual(work["outcome"], "partial")
                self.assertEqual(event["status"], "partial")
                self.assertEqual(event["text"], result.full_result + suffix)

    def test_aggregate_outcome_does_not_replace_individual_tool_results(self):
        failed = {"status": "failed", "name": "ask_backend", "arguments": {"task": "写文件"}}
        work = {"outcome": "partial", "tool_calls": [{"status": "ok"}, failed]}
        self.assertEqual(_tool_status({"status": "ok"}, work), "completed")
        self.assertEqual(_tool_status(failed, work), "failed")
        self.assertEqual(_tool_status(dict(failed, status="duplicate"), work), "failed")
        self.assertEqual(_tool_status({"status": "delegated"}, {}), "failed")
        self.assertEqual(_tool_status({"status": "delegated"}, {"outcome": "completed"}), "completed")
