"""Replay camera tasks up to the Codex turn boundary without sending data."""
import asyncio
from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from demos.model.daily_link import connect
from demos.server.host import LocalAgent
from harness.agents.contracts import AgentResult
from harness.examples.replay import DemoTokenizer, block


class FrameSharing(unittest.IsolatedAsyncioTestCase):
    async def replay(self, task, *, grant=None, frames=12):
        tok = DemoTokenizer()
        paths, turns = [], []
        queue = asyncio.Queue()

        async def turn(run, params):
            turns.append(run.request.objective)
            for item in params["input"]:
                if item["type"] == "localImage":
                    path = Path(item["path"])
                    self.assertTrue(path.is_file())
                    self.assertFalse(path.is_relative_to(workspace))
                    paths.append(path)
            return AgentResult("completed", "表格已整理。")

        with (tempfile.TemporaryDirectory() as directory,
              patch("shutil.which", return_value="/mock/codex"),
              patch("subprocess.run", return_value=SimpleNamespace(
                  returncode=0, stdout=b"Logged in using ChatGPT", stderr=b"")),
              patch("harness.agents.codex.AppServer", autospec=True) as server,
              patch("harness.agents.codex.CodexAgentProvider._run_turn", side_effect=turn),
              patch("httpx.AsyncClient.send", side_effect=AssertionError("network disabled"))):
            root = Path(directory).resolve()
            workspace = root / "workspace"
            agent = LocalAgent(workspace, root, environ={})
            self.assertTrue(agent.check_codex(prepare=True)["ready"])
            client = server.return_value
            client.failure = None
            client.process = SimpleNamespace(returncode=None)
            client.request.return_value = {"thread": {"id": "test-thread"}}
            options = {} if grant is None else {"share_frames": grant}
            async with connect(SimpleNamespace(agent=agent), tok, agent="codex", **options) as link:
                async def step(index, text="<|listen|>", frame=None, calls=()):
                    await link.before(index, bytes(16000), frame)
                    chunk = SimpleNamespace(token_ids=tok.encode(text), calls=calls)
                    await link.after(index, {"native": chunk}, queue)

                for i in range(frames):
                    jpeg = BytesIO()
                    Image.new("RGB", (8, 8), (20 * i, 11, 90)).save(jpeg, "JPEG")
                    await step(i, frame=jpeg.getvalue())
                span = block("ask_backend", {"task": task})
                await step(frames, "<|speak|>" + span + "<|turn_eos|><|chunk_eos|>",
                           calls=[{"request_id": "visual"}])
                await step(frames + 1)
                await link.session.wait_ready(3)
                await step(frames + 2)
                self.assertFalse(link.pending)
                result = queue.get_nowait()
                self.assertTrue(all(not path.exists() for path in paths))
            self.assertFalse(list(workspace.rglob("*.jpg")))
            return turns, paths, result

    async def test_camera_opt_in_defaults_off(self):
        turns, paths, event = await self.replay("根据当前画面整理表格")
        self.assertEqual((turns, paths), ([], []))
        self.assertEqual(event["status"], "incomplete")
        self.assertIn("未授权", event["text"])

    async def test_opt_in_is_scoped_to_visual_tasks_and_cleans_up(self):
        for task, expected in (("根据当前画面整理表格", 5), ("整理表格", 0),
                               ("查找字符串“current frame”", 0)):
            with self.subTest(task=task):
                turns, paths, event = await self.replay(task, grant=True)
                self.assertEqual(turns, [task])
                self.assertEqual(len(paths), expected)
                self.assertEqual(event["status"], "completed")

    async def test_no_recent_frame_cannot_complete(self):
        turns, paths, event = await self.replay("根据当前画面整理表格", grant=True, frames=0)
        self.assertEqual((turns, paths), ([], []))
        self.assertEqual(event["status"], "incomplete")
