"""No model, network or real Codex process is needed for these PA tests."""

import asyncio
import json
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, patch

from harness.agents.contracts import AgentEvent, AgentResult
from harness.examples.office import traces
from harness.examples.replay import DemoTokenizer, Replay, block
from harness.protocol import open_omni
from harness.protocol.direct import is_followup, is_progress, wants_camera

LOOKUP = block("get_employee_assets", {"employee_id": "E001"})
ALLOWED = ("get_employee_assets", "ask_backend")


def ask(task):
    return block("ask_backend", {"task": task})


@asynccontextmanager
async def native(allow=ALLOWED, *, installed=True, proactive=False):
    with tempfile.TemporaryDirectory() as d:
        config = Path(d) / "setup.json"
        config.write_text(json.dumps({
            "workspace": d,
            "routing": {"provider": "gemini", "mode": "auto"},
            "responses": {"provider": "gemini"},
            "feedback": {"journal_path": ":memory:", "proactive_progress": proactive,
                         "progress_interval_s": 0.03, "poll_s": 0.01},
        }))
        tok = DemoTokenizer()
        with (
            patch("harness.config.settings.shutil.which", return_value="codex" if installed else None),
            patch("harness.core.factory.task_backends", side_effect=AssertionError("unused API")),
            patch("harness.agents.CodexAgentProvider.run", new_callable=AsyncMock) as run,
        ):
            run.return_value = AgentResult("completed", "表格已整理。")
            async with open_omni(traces, tok, config_path=config, direct_general=True, share_frames=True,
                                 allow=allow) as session:
                yield session, Replay(session, tok), run


class DirectGeneral(unittest.IsolatedAsyncioTestCase):
    def test_conservative_cues(self):
        self.assertTrue(is_progress("查询刚刚任务的进度"))
        self.assertTrue(is_progress("Check the progress of the last task?"))
        self.assertFalse(is_progress("查看快递物流进度"))
        self.assertTrue(is_followup("继续上一个任务，在表格中新增一列"))
        self.assertFalse(is_followup("接着，新建一个项目"))
        self.assertFalse(wants_camera("不要根据当前画面判断"))
        self.assertFalse(wants_camera("开发一个摄像头控制器"))
        self.assertTrue(wants_camera("看一下当前画面"))
        self.assertTrue(wants_camera("Describe the current frame"))
        self.assertTrue(wants_camera("What's in the camera feed?"))
        self.assertFalse(wants_camera("请在项目中查找字符串“current frame”"))
        self.assertFalse(wants_camera("请解释代码里的 camera feed 是什么意思"))
        self.assertFalse(wants_camera("翻译「根据当前画面整理表格」"))

    async def test_failed_and_cancelled_tasks(self):
        async with native() as (session, replay, run):
            await replay.turn([ask("写第一份笔记")])
            run.return_value = AgentResult("failed", "没有权限。")
            back = await replay.turn([ask("写第二份笔记")])
            self.assertEqual(session.work(back.work_id)["tool_calls"][0]["status"], "failed")
            started = asyncio.Event()
            stopped = asyncio.Event()

            async def slow(request, emit):
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    stopped.set()

            run.side_effect = slow
            await replay.unit("<|speak|>" + ask("继续上一个任务，追加一行") + "<|turn_eos|>")
            await asyncio.wait_for(started.wait(), 2)
            self.assertIsNone(run.await_args.args[0].parent_work_id)
            await session.close()
            self.assertTrue(stopped.is_set())

    async def test_disabled_and_missing(self):
        for allow, installed in [(ALLOWED[:1], True), (ALLOWED, False)]:
            async with native(allow, installed=installed) as (session, replay, run):
                self.assertEqual(session.registry.names, ALLOWED[:1])
                result = await replay.turn([ask("写文件"), LOOKUP])
                self.assertIn("V202", result.text)
                self.assertEqual(session.work(result.work_id)["tool_calls"][0]["status"], "not_enabled")
                run.assert_not_awaited()

    async def test_cues_for_history_and_progress_only(self):
        async with native() as (session, replay, run):
            self.assertEqual(session.registry.names, ALLOWED)
            self.assertFalse(session.execution.has_planner)
            first = await replay.turn([ask("制作表格")])
            self.assertEqual(first.text, "<backend>表格已整理。</backend>")
            self.assertEqual(session.work(first.work_id)["tool_calls"][0]["status"], "delegated")
            answer = await replay.turn([ask("查询刚刚任务的进度")])
            self.assertIn("表格已整理", answer.text)
            run.assert_awaited_once()
            await replay.turn([ask("继续上一个任务，追加一列")])
            self.assertEqual(run.await_args.args[0].parent_work_id, first.work_id)
            await replay.turn([ask("新建文件")])
            self.assertIsNone(run.await_args.args[0].parent_work_id)
            self.assertEqual(run.await_count, 3)

    async def test_call_order_and_capture_scope(self):
        async with native() as (session, replay, run):
            task = ask("整理表格")
            chunks = "<|speak|>" + LOOKUP + task + LOOKUP + task + "<|turn_eos|>"
            _, output = await replay.unit(chunks, frame=b"private")
            a, b = output.work_ids
            self.assertEqual(output.call_work_ids, (a, b, a, b))
            await replay.unit("<|listen|>")
            for _ in range(2):
                await session.wait_ready()
                await replay.unit("<|listen|>")
            run.assert_awaited_once()
            request = run.await_args.args[0]
            self.assertEqual(request.context["arguments"]["input_mode"], "text")
            self.assertEqual(request.images, ())
            # Isolate the router from the optional image decoder in this unit test.
            with patch("harness.agents.vision._image_bytes", return_value=b"decoded"):
                await replay.turn([ask("根据当前画面整理表格")])
            self.assertEqual(run.await_count, 2)
            self.assertEqual(run.await_args.args[0].context["arguments"]["input_mode"], "text_multimodal")

    async def test_running_progress_uses_public_commentary(self):
        async with native(proactive=True) as (session, replay, run):
            wait = asyncio.Event()

            async def slow(request, emit):
                await emit(AgentEvent(request.session_id, request.work_id, "running"))
                await wait.wait()
                return AgentResult("completed", "表格已保存。")

            run.side_effect = slow
            inspect = AsyncMock(return_value={"items": [
                {"type": "commandExecution", "text": "private"},
                {"type": "publicCommentary", "text": "正在核对金额。"},
            ]})
            with patch.object(session.execution._general, "read_progress", inspect):
                _, output = await replay.unit("<|speak|>" + ask("整理表格") + "<|turn_eos|>")
                await replay.unit("<|listen|>")
                await session.wait_ready(2)
                notice, _ = await replay.unit("<|listen|>")
                self.assertFalse(notice.terminal)
                self.assertEqual(notice.text, "<backend>正在核对金额。</backend>")
                wait.set()
                await session.wait_ready(2)
                final, _ = await replay.unit("<|listen|>")
                self.assertTrue(final.terminal)
                self.assertEqual(final.work_id, output.work_id)
                self.assertIn("已保存", final.text)
                run.assert_awaited_once()
