"""Exercise a trusted tools module without a GPU, CLI or external API."""
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient

from demos.__main__ import main
from demos.model import daily_link
from demos.server.app import create_app
from demos.server.host import LocalAgent
from demos.tests.test_delegation import ORIGIN, PromptRecorder, assert_pa_tools
from harness import Fact, Traces
from harness.agents.api import APIProfile
from harness.examples.replay import DemoTokenizer, Replay, block
from harness.tools import load_catalog


# This test module doubles as the local module imported by the host.
def register(traces):
    @traces.trace(parameters={"floor": "楼层"}, speak_fields=("room", "seats"),
                  pa_instruction="自定义会议室规则", pa_example="自定义会议室示例")
    def find_room(floor: int, building: str = "main"):
        """查询会议室和座位数。"""
        return Fact("本地文本", {"room": f"R{floor}01", "seats": 8, "private": "secret"})


class CustomTools(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch("httpx.AsyncClient.send", side_effect=AssertionError("network")))
        self.enterContext(patch("asyncio.create_subprocess_exec", side_effect=AssertionError("CLI")))

    def test_restricting_tools_changes_only_the_function_list(self):
        catalog = load_catalog()
        for name in ("check_workday", "get_exchange_rate"):
            limited = catalog.restrict(ask_backend=True, allow=[name, "ask_backend"])
            prompt = daily_link.system_prompt(limited, "codex")
            functions = assert_pa_tools(self, prompt)
            self.assertEqual([item["name"] for item in functions], [name, "ask_backend"])

    def test_web_and_all_accept_a_local_module(self):
        for mode in ("web", "all"):
            with (
                self.subTest(mode=mode),
                patch("sys.argv", ["demos", mode, "--tools-module", "my_tools"]),
                patch("demos.model.load.model_root"),
                patch("demos.server.host.run") as run,
            ):
                main()
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0].tools_module, "my_tools")

    def test_one_registration_serves_previews_and_sessions(self):
        hook = self.enterContext(patch.object(sys.modules[__name__], "register", wraps=register))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = LocalAgent(root / "workspace", root, environ={})
        token = agent.profiles.save("deepseek", {"api_key": "example-only"})
        protocols = ["venus-v1", "venus." + agent.ticket, "provider." + token]
        cfg = SimpleNamespace(harness=True, runtime=root, agent=agent, trace=False,
                              harness_data=None, tools_module=__name__)
        model = PromptRecorder()
        pool = self.enterContext(ThreadPoolExecutor(max_workers=1))
        app = create_app(cfg, model, pool)
        hook.assert_called_once()
        client = self.enterContext(TestClient(app))
        preview = client.get("/api/tools", headers=ORIGIN).json()
        self.assertEqual(preview["direct"], [])
        for provider in ("codex", "gemini", "deepseek"):
            functions = {item["name"]: item for item in preview[provider]}
            self.assertEqual([item["name"] for item in preview[provider]], [
                "get_exchange_rate", "check_workday", "find_room", "ask_backend",
            ])
            room = functions["find_room"]
            self.assertEqual(room["description"], "查询会议室和座位数。")
            params = room["parameters"]
            self.assertEqual(params["required"], ["floor"])
            self.assertFalse(params["additionalProperties"])
            self.assertEqual(params["properties"]["floor"], {"type": "integer", "description": "楼层"})
            self.assertEqual(params["properties"]["building"]["type"], "string")

        for mode in ("deepseek", "direct", "deepseek"):
            enabled = mode != "direct"
            path = "/ws?agent=deepseek" if enabled else "/ws"
            with client.websocket_connect(path, headers=ORIGIN.copy(),
                                          subprotocols=protocols if enabled else []) as ws:
                ready = ws.receive_json()
                self.assertEqual(ready["type"], "ready")
                self.assertEqual(ready["tool_definitions"], preview[mode])
                self.assertEqual(ready["tools"], [item["name"] for item in preview[mode]])
                self.assertEqual(client.get("/api/status").json()["tools"], ready["tools"])
                prompt = model.prompts[-1]
                self.assertEqual(assert_pa_tools(self, prompt), preview[mode])
                self.assertNotIn("自定义会议室规则", prompt)
                self.assertNotIn("自定义会议室示例", prompt)
                ws.send_json({"type": "stop_session"})
                with self.assertRaises(WebSocketDisconnect):
                    ws.receive_json()
        self.assertEqual(client.get("/api/tools").json(), preview)
        hook.assert_called_once()

    async def test_only_declared_facts_are_sent_and_the_reply_must_preserve_them(self):
        cfg = SimpleNamespace(harness_data=None, tool_catalog=load_catalog(__name__))
        tok = DemoTokenizer()
        profile = APIProfile("deepseek", "deepseek-test", "example-only")
        args = {"floor": 3, "building": "west-wing"}
        call = block("find_room", args)
        spoken = "R301 会议室能坐 8 人。"
        with patch("harness.agents.api.TextAPIAgent.polish_text", autospec=True) as polish:
            async with daily_link.connect(cfg, tok, agent="deepseek", api_profile=profile) as link:
                replay = Replay(link.session, tok)
                polish.return_value = spoken
                feedback = await replay.turn([call])
                self.assertEqual(feedback.text, f"<backend>{spoken}</backend>")
                record = link.session.work(feedback.work_id)["tool_calls"][0]
                self.assertEqual(record["status"], "ok")
                self.assertEqual(record["arguments"], args)
                self.assertEqual(record["data"]["private"], "secret")
                polish.assert_awaited_once()
                _, prompt, _ = polish.await_args.args
                for value in ("room", "seats", "R301", "8"):
                    self.assertIn(value, prompt)
                for value in ("private", "secret", "本地文本", "west-wing"):
                    self.assertNotIn(value, prompt)

                for wrong in ("R301 会议室能坐 9 人。", "R301 会议室能坐 80 人。", "能坐 8 人的是 R301。"):
                    with self.subTest(reply=wrong):
                        polish.reset_mock()
                        polish.return_value = wrong
                        feedback = await replay.turn([call])
                        polish.assert_awaited_once()
                        self.assertEqual(feedback.text, "<backend>后台播报系统有问题，请排查</backend>")
                        work = link.session.work(feedback.work_id)
                        self.assertEqual(work["outcome"], "failed")
                        self.assertEqual(work["tool_calls"][0]["status"], "polish_failed")

    async def test_missing_or_nested_values_never_reach_the_provider(self):
        def incomplete(traces):
            @traces.trace(speak_fields=("room",))
            def lookup(nested: bool):
                return {"room": {"private": "secret"}} if nested else {"private": "secret"}

        with patch.object(sys.modules[__name__], "register", incomplete):
            cfg = SimpleNamespace(harness_data=None, tool_catalog=load_catalog(__name__))
        tok = DemoTokenizer()
        profile = APIProfile("deepseek", "deepseek-test", "example-only")
        with patch("harness.agents.api.TextAPIAgent.polish_text", autospec=True) as polish:
            async with daily_link.connect(cfg, tok, agent="deepseek", api_profile=profile) as link:
                replay = Replay(link.session, tok)
                for nested in (False, True):
                    feedback = await replay.turn([block("lookup", {"nested": nested})])
                    self.assertEqual(link.session.work(feedback.work_id)["outcome"], "failed")
                    self.assertNotIn("secret", feedback.text)
                polish.assert_not_called()

    def test_undeclared_fields_are_allowed_only_for_standalone_traces(self):
        def local_only(traces):
            @traces.trace
            def lookup():
                return Fact("本地文本", {"private": "secret"})

        traces = Traces()
        local_only(traces)
        self.assertEqual(traces.registry().names, ("lookup",))
        with patch.object(sys.modules[__name__], "register", local_only):
            with self.assertRaisesRegex(ValueError, "speak_fields"):
                load_catalog(__name__)
