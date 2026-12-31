"""Exercise the real Codex input lifecycle with a local turn stub."""
import asyncio
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from harness.agents.codex import CodexAgentProvider
from harness.agents.config import GeneralAgentConfig
from harness.agents.contracts import AgentImage, AgentInput, AgentRequest, AgentResult


class CodexFrames(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name).resolve()
        self.root = self.base / "workspace"
        self.agent = CodexAgentProvider(GeneralAgentConfig(workspace=self.root))
        self.addAsyncCleanup(self.agent.aclose)
        self.frames = tuple(AgentInput(f"frame-{i}.jpg", bytes([i]), "image/jpeg") for i in range(5))
        self.request = AgentRequest(
            "session", "first", "根据当前画面整理表格", inputs=self.frames,
            images=tuple(AgentImage(item.name) for item in self.frames),
        )

    async def test_frame_paths_expire_before_continuation_but_artifacts_remain(self):
        paths = []
        workspaces = []

        async def turn(run, params):
            workspaces.append(run.context.workspace)
            images = [Path(i["path"]) for i in params["input"] if i["type"] == "localImage"]
            if run.request.parent_work_id:
                self.assertEqual(images, [])
                self.assertTrue(all(not p.parent.exists() for p in paths))
                self.assertEqual((run.context.workspace / "table.csv").read_text(), "result")
                return AgentResult("completed", "continued")
            paths.extend(images)
            self.assertEqual([p.read_bytes() for p in paths], [f.data for f in self.frames])
            self.assertTrue(all(not p.is_relative_to(self.root) for p in paths))
            (run.context.workspace / "table.csv").write_text("result")
            return AgentResult("completed", "ok", artifacts=(run.context.artifact("table.csv"),))

        with (patch("harness.agents.codex.AppServer", autospec=True) as app,
              patch.object(self.agent, "_run_turn", side_effect=turn)):
            client = app.return_value
            client.failure = None
            client.process = SimpleNamespace(returncode=None)
            client.request.return_value = {"thread": {"id": "thread"}}
            result = await self.agent.run(self.request, AsyncMock())
            self.assertTrue(all(not p.parent.exists() for p in paths))
            self.assertEqual(Path(result.artifacts[0].path).read_text(), "result")
            followup = AgentRequest("session", "second", "继续编辑", parent_work_id="first")
            await self.agent.run(followup, AsyncMock())
            self.assertEqual(workspaces[0], workspaces[1])
            client.request.assert_awaited_once()

    async def test_input_preparation_failure_removes_already_written_frames(self):
        invalid = replace(self.request, inputs=(*self.frames, self.frames[0]))
        with patch("tempfile.tempdir", str(self.base)), patch.object(self.agent, "_execute") as execute:
            with self.assertRaisesRegex(ValueError, "duplicate input"):
                await self.agent.run(invalid, AsyncMock())
            execute.assert_not_called()
            self.assertEqual(list(self.base.rglob("*.jpg")), [])
            self.assertEqual(list(self.base.glob("venus-frames-*")), [])

    async def test_overlapping_error_and_cancellation_clean_only_their_own_frames(self):
        paths = {}
        started = asyncio.Event()

        async def execute(run, root):
            path = Path(run.context.inputs[self.frames[0].name]["path"])
            paths[run.request.work_id] = path
            self.assertTrue(path.is_file())
            if run.request.work_id == "first":
                started.set()
                await asyncio.Future()
            raise RuntimeError("mock failure")

        with patch.object(self.agent, "_execute", side_effect=execute):
            task = asyncio.create_task(self.agent.run(self.request, AsyncMock()))
            await asyncio.wait_for(started.wait(), 3)
            with self.assertRaisesRegex(RuntimeError, "mock failure"):
                await self.agent.run(replace(self.request, work_id="other"), AsyncMock())
            self.assertFalse(paths["other"].parent.exists())
            self.assertTrue(paths["first"].is_file())
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertFalse(paths["first"].parent.exists())
