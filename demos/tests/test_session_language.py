"""Session-scoped feedback without a GPU, agent process or live API."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient

from demos.model import daily_link
from demos.server.app import create_app
from harness.agents.api import APIProfile
from harness.config.settings import save_setup
from harness.examples.replay import DemoTokenizer, Replay, block
from harness.tools import load_catalog


class LanguageHandshake(unittest.TestCase):
    def test_language_is_per_connection_and_rejects_ambiguous_input(self):
        model = SimpleNamespace(tokenizer=DemoTokenizer(), begin=Mock(), finish=Mock())
        cfg = SimpleNamespace(harness=True, trace=False)
        with (ThreadPoolExecutor(1) as pool, TestClient(create_app(cfg, model, pool)) as client,
              patch.object(daily_link, "connect", wraps=daily_link.connect) as connect):
            for query, expected in [("?language=en", "en"), ("", "zh"), ("?language=zh", "zh")]:
                with client.websocket_connect("/ws" + query) as ws:
                    ready = ws.receive_json()
                    self.assertEqual(ready["language"], expected)
                    self.assertEqual(connect.call_args.kwargs["language"], expected)
                    self.assertEqual(model.begin.call_args.args[1], daily_link.describe())
                    ws.send_json({"type": "stop_session"})
                    with self.assertRaises(WebSocketDisconnect):
                        ws.receive_json()
            for value in ("", "fr", "en&language=zh", "en&language=en"):
                with self.assertRaises(WebSocketDisconnect) as error:
                    with client.websocket_connect("/ws?language=" + value):
                        self.fail("invalid language accepted")
                self.assertEqual(error.exception.code, 1008)
            self.assertEqual(model.begin.call_count, 3)


class FeedbackLanguage(unittest.IsolatedAsyncioTestCase):
    async def test_visual_refusal_and_progress_follow_session_not_task_text(self):
        tok = DemoTokenizer()
        with (tempfile.TemporaryDirectory() as tmp, patch("shutil.which", return_value="/mock/codex"),
              patch("asyncio.create_subprocess_exec", side_effect=AssertionError("agent started")),
              patch("httpx.AsyncClient.send", side_effect=AssertionError("outbound request"))):
            path = Path(tmp) / "config.json"
            save_setup({"workspace": tmp, "feedback": {"journal_path": ":memory:"}}, path)
            saved = path.read_bytes()
            cfg = SimpleNamespace(agent=SimpleNamespace(path=path), tool_catalog=load_catalog())
            for name in ("codex", "gemini", "deepseek"):
                profile = None if name == "codex" else APIProfile(name, name + "-test", "test-only")
                for lang in ("en", "zh"):
                    with self.subTest(agent=name, language=lang):
                        async with daily_link.connect(cfg, tok, agent=name, api_profile=profile,
                                                      language=lang) as link:
                            self.assertEqual(link.session.language, lang)
                            self.assertEqual(link.prompt, daily_link.describe(name))
                            self.assertEqual(link.tool_definitions, daily_link.tool_catalog()[name])
                            replay = Replay(link.session, tok)
                            refusal = await replay.turn([block("ask_backend", {"task": "Describe the current frame"})])
                            work = link.session.work(refusal.work_id)
                            self.assertEqual(daily_link._tool_status(work["tool_calls"][0], work), "incomplete")
                            if lang == "en":
                                self.assertIn("frame sharing" if name == "codex" else "text", refusal.text.lower())
                                self.assertNotRegex(refusal.text, r"[\u4e00-\u9fff]")
                            else:
                                self.assertIn("画面", refusal.text)
                            status = await replay.turn([block("ask_backend", {"task": "Any progress?"})])
                            self.assertEqual(status.text, refusal.text)
            self.assertEqual(path.read_bytes(), saved)

    async def test_shared_catalog_localizes_errors_and_polish(self):
        tok = DemoTokenizer()
        source = AsyncMock()
        source.holidays.return_value = {}
        profile = APIProfile("deepseek", "deepseek-test", "test-only")
        with (patch("harness.tools.daily.queries.configured_source", return_value=source),
              patch("httpx.AsyncClient.send", side_effect=AssertionError("outbound request")),
              patch("harness.agents.api.TextAPIAgent.polish_text", autospec=True) as polish):
            cfg = SimpleNamespace(tool_catalog=load_catalog())
            for lang, error, reply in [
                ("en", "different currencies", "2026-12-29 is a workday."),
                ("zh", "两种不同货币", "2026年12月29日是工作日。"),
            ]:
                async with daily_link.connect(cfg, tok, agent="deepseek", api_profile=profile,
                                              language=lang) as link:
                    replay = Replay(link.session, tok)
                    invalid = block("get_exchange_rate", {"from_currency": "USD", "to_currency": "USD"})
                    self.assertIn(error, (await replay.turn([invalid])).text)
                    polish.return_value = reply
                    result = await replay.turn([block("check_workday", {"date": "2026-12-29"})])
                    self.assertEqual(result.text, f"<backend>{reply}</backend>")
                    self.assertEqual(polish.await_args.args[-1], lang)
