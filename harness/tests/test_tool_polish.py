"""Offline fixtures only. Never launch a CLI or reach a model endpoint."""
import asyncio
import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx

from harness.agents.api import APIProfile, TextAPIAgent, create_api_owner
from harness.agents.codex import CodexAgentProvider
from harness.agents.config import GeneralAgentConfig
from harness.examples.replay import DemoTokenizer, Replay, block
from harness.protocol import Traces, open_omni
from harness.tools.polish import ToolPolishError, polish_tool_result


FX = {"as_of": "2026-12-29", "amount": "100", "from_currency": "USD",
      "converted": "699.23", "to_currency": "CNY", "source": "private-source"}
CN = "按2026年12月29日的参考汇率，100美元约合699.23元人民币。"
EN = "At the ECB reference rate on 2026-12-29, 100 USD is about 699.23 CNY."
DAYS = {"days": [
    {"date": "2027-01-02", "status": "holiday", "is_workday": False, "holiday": "元旦"},
    {"date": "2027-01-03", "status": "makeup_workday", "is_workday": True, "holiday": "元旦"},
], "calendar": "private-calendar"}
CAL = "按中国内地的安排，2027年1月2日是元旦放假，2027年1月3日是元旦补班。"
KEY = "test-key-only"


class ToolPolish(unittest.IsolatedAsyncioTestCase):
    async def test_structured_tool_to_backend_and_failure(self):
        traces = Traces()

        @traces.trace
        def get_exchange_rate():
            return FX

        profile = APIProfile("deepseek", "deepseek-test", KEY)
        answers = iter((CN, CN.replace("699.23", "888")))

        def handler(req):
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "stop", "message": {"content": next(answers)},
            }]})

        owner = create_api_owner(profile, transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(owner.aclose)
        tok = DemoTokenizer()
        async with open_omni(traces, tok, owner=owner, direct_general=True, polish_tools=True) as session:
            replay = Replay(session, tok)
            first = await replay.turn([block("get_exchange_rate", {})])
            self.assertEqual(first.text, "<backend>" + CN + "</backend>")
            self.assertEqual(session.work(first.work_id)["tool_calls"][0]["data"], FX)
            second = await replay.turn([block("get_exchange_rate", {})])
            self.assertEqual(second.text, "<backend>后台播报系统有问题，请排查</backend>")
            self.assertEqual(session.work(second.work_id)["tool_calls"][0]["status"], "polish_failed")

    async def test_both_providers_stateless_and_redirect_free(self):
        for provider, expected, language in (("gemini", CN, "zh"), ("deepseek", EN, "en")):
            calls = []

            def respond(req):
                calls.append(req)
                if provider == "gemini":
                    return httpx.Response(200, json={"candidates": [{
                        "finishReason": "STOP", "content": {"parts": [{"text": expected}]},
                    }]})
                return httpx.Response(200, json={"choices": [{
                    "finish_reason": "stop", "message": {"content": expected},
                }]})

            profile = APIProfile(provider, provider + "-test", KEY)
            agent = TextAPIAgent(profile, transport=httpx.MockTransport(respond))
            agent._history["sentinel"] = "other private work"
            output = await polish_tool_result(agent, "get_exchange_rate", FX, language)
            self.assertEqual(output, expected)
            self.assertEqual(agent._history, {"sentinel": "other private work"})
            self.assertFalse(agent._tasks)
            self.assertEqual(len(calls), 1)
            body = json.loads(calls[0].content)
            self.assertNotIn(KEY, str(body))
            self.assertNotIn("private", str(body))
            self.assertIn("699.23", str(body))
            self.assertIn("from_currency", str(body))
            self.assertNotIn(expected, str(body))
            self.assertNotIn("tools", body)
            await agent.aclose()

    async def test_codex_read_only_ephemeral_no_history_or_tools(self):
        agent = CodexAgentProvider(GeneralAgentConfig(command=("test-codex", "app-server")))
        proc = Mock(returncode=0)
        proc.communicate = AsyncMock()
        with (patch("harness.tools.polish.codex_environment", return_value={"PATH": "mock"}),
              patch("harness.tools.polish.asyncio.create_subprocess_exec", return_value=proc) as spawn):
            def write_reply(prompt):
                self.assertIn(b"is_workday", prompt)
                self.assertNotIn(b"private", prompt)
                Path(spawn.call_args.kwargs["cwd"], "speech.txt").write_text(CAL, encoding="utf-8")

            proc.communicate.side_effect = write_reply
            self.assertEqual(await polish_tool_result(agent, "check_workday", DAYS, "zh"), CAL)
        args = spawn.call_args.args
        self.assertEqual(spawn.call_args.kwargs["env"], {"PATH": "mock"})
        self.assertEqual(args[:2], ("test-codex", "exec"))
        self.assertEqual(args[args.index("--sandbox") + 1], "read-only")
        for flag in ("--ephemeral", "--ignore-user-config", "features.shell_tool=false",
                     "mcp_servers={}", "features.hooks=false", 'web_search="disabled"'):
            self.assertIn(flag, args)
        self.assertNotIn("resume", args)
        self.assertEqual(args[-1], "-")
        self.assertFalse(Path(spawn.call_args.kwargs["cwd"]).exists())
        self.assertFalse(agent._history)

    async def test_reject_changed_facts_markup_and_diagnostics(self):
        agent = TextAPIAgent(APIProfile("gemini", "gemini-test", KEY))
        with patch.object(agent, "polish_text", new_callable=AsyncMock) as request:
            for reply in (CN.replace("100", "1000"), CN.replace("699.23", "699.22"),
                          CN.replace("美元", "欧元"), CN.replace("29日", "30日"),
                          CN + "还要加5元。", CN + "<delegate>", CN + KEY, json.dumps(FX),
                          CN + "密钥错误", CN + "\nerror", ""):
                request.return_value = reply
                with self.assertRaises(ToolPolishError) as failure:
                    await polish_tool_result(agent, "get_exchange_rate", FX, "zh")
                self.assertEqual(str(failure.exception), "tool feedback unavailable")
            for reply in (CAL.replace("补班", "放假"), CAL.replace("放假", "补班"),
                          CAL.replace("是元旦补班", "不是元旦补班"), CAL.split("，")[-1]):
                request.return_value = reply
                with self.assertRaises(ToolPolishError):
                    await polish_tool_result(agent, "check_workday", DAYS, "zh")
            request.reset_mock()
            for name, data in (("ask_backend", FX), ("check_workday", {"days": []}),
                               ("get_exchange_rate", dict(FX, amount="secret")),
                               ("check_workday", {"days": [dict(DAYS["days"][0], is_workday=True)]})):
                with self.assertRaises(ToolPolishError):
                    await polish_tool_result(agent, name, data, "zh")
            request.assert_not_called()

    async def test_regular_days_and_status_specific_clarifications(self):
        agent = TextAPIAgent(APIProfile("gemini", "gemini-test", KEY))
        data = {"days": [
            {"date": "2027-01-08", "status": "workday", "is_workday": True},
            {"date": "2027-01-09", "status": "weekend", "is_workday": False},
        ]}
        cn = "2027年1月8日是工作日，需要上班，2027年1月9日周末休息，不用上班。"
        en = "2027-01-08 is a regular workday, and 2027-01-09 is a weekend day off."
        with patch.object(agent, "polish_text", new_callable=AsyncMock) as request:
            for lang, reply in (("zh", cn), ("en", en)):
                request.return_value = reply
                self.assertEqual(await polish_tool_result(agent, "check_workday", data, lang), reply)
            for reply in (cn.replace("需要", "不用"), cn.replace("不用", "需要")):
                request.return_value = reply
                with self.assertRaises(ToolPolishError):
                    await polish_tool_result(agent, "check_workday", data, "zh")

    async def test_api_failure_redaction_and_redirect(self):
        for response in (httpx.Response(307, headers={"location": "https://invalid.invalid"}),
                         httpx.Response(401, text=KEY), httpx.Response(200, json={
                             "choices": [{"finish_reason": "stop", "message": {"content": KEY}}],
                         })):
            send = Mock(return_value=response)
            agent = TextAPIAgent(APIProfile("deepseek", "deepseek-test", KEY),
                                 transport=httpx.MockTransport(send))
            with self.assertRaises(ToolPolishError) as caught:
                await polish_tool_result(agent, "get_exchange_rate", FX, "zh")
            send.assert_called_once()
            self.assertNotIn(KEY, str(caught.exception))
            self.assertFalse(agent._tasks)

    async def test_cancel_stops_codex_without_fallback(self):
        proc = Mock(returncode=None, communicate=AsyncMock(side_effect=asyncio.CancelledError),
                    wait=AsyncMock(return_value=-15))
        with (patch("harness.tools.polish.codex_environment", return_value={}),
              patch("harness.tools.polish.asyncio.create_subprocess_exec", return_value=proc)):
            with self.assertRaises(asyncio.CancelledError):
                await polish_tool_result(CodexAgentProvider(GeneralAgentConfig()),
                                         "get_exchange_rate", FX, "zh")
        proc.terminate.assert_called_once()
        proc.wait.assert_awaited_once()
