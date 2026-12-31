"""In-memory provider and duplex boundary tests. Every HTTP call is mocked."""

import asyncio
from dataclasses import FrozenInstanceError
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from harness.agents.api import APIProfile, TextAPIAgent, create_api_owner
from harness.agents.contracts import AgentRequest
from harness.core.contracts.errors import BackendError
from harness.examples.office import traces
from harness.examples.replay import DemoTokenizer, Replay, block
from harness.protocol import open_omni


KEY = "fake-api-test-only"
GEMINI = APIProfile("gemini", "gemini-flash-latest", KEY)
DEEPSEEK = APIProfile("deepseek", "deepseek-flash", KEY)


def ask(task):
    return block("ask_backend", {"task": task})


def reply(profile, text="这是答案。"):
    if profile.provider == "gemini":
        return httpx.Response(200, json={"candidates": [{
            "finishReason": "STOP", "content": {"parts": [
                {"thought": True, "text": "private"}, {"text": text},
            ]},
        }]})
    return httpx.Response(200, json={"choices": [{
        "finish_reason": "stop", "message": {"reasoning_content": "private", "content": text},
    }]})


class TextAPI(unittest.IsolatedAsyncioTestCase):
    def test_profile(self):
        self.assertNotIn(KEY, repr(GEMINI))
        with self.assertRaises(FrozenInstanceError):
            GEMINI.model = "changed"
        for provider, model, key in (
            ("other", "gemini-flash", KEY),
            ("deepseek", "gemini-flash", KEY),
            ("gemini", "gemini-../path", KEY),
            ("gemini", "gemini-model?arg=x", KEY),
            ("gemini", "gemini-flash", "\nheader"),
            ("deepseek", "deepseek-flash", ""),
        ):
            with self.assertRaises(ValueError):
                APIProfile(provider, model, key)

    async def test_direct_tools_and_text_only(self):
        for profile in (GEMINI, DEEPSEEK):
            sent = []

            def handler(req):
                sent.append(req)
                return reply(profile)

            with patch("harness.core.bridge.execution.CodexAgentProvider.run") as codex:
                owner = create_api_owner(profile, transport=httpx.MockTransport(handler))
                self.addAsyncCleanup(owner.aclose)
                tok = DemoTokenizer()
                async with open_omni(traces, tok, owner=owner, direct_general=True) as session:
                    replay = Replay(session, tok)
                    lookup = await replay.turn([block("get_employee_assets", {"employee_id": "E001"})])
                    self.assertIn("V202", lookup.text)
                    _, out = await replay.unit("<|speak|>" + ask("根据当前画面计算") + "<|turn_eos|>",
                                               frame=b"unavailable private frame")
                    await replay.unit("<|listen|>")
                    await session.wait_ready()
                    limited, _ = await replay.unit("<|listen|>")
                    self.assertEqual(limited.work_id, out.work_id)
                    self.assertIn("只支持文本", limited.text)
                    self.assertEqual(sent, [])
                    answer = await replay.turn([ask("帮忙计算")])
                    self.assertEqual(answer.text, "<backend>这是答案。</backend>")
                    self.assertNotIn(KEY, str(session.work(answer.work_id)))
                    await replay.turn([ask("继续上一个任务，列出步骤")])
                    codex.assert_not_called()
            self.assertEqual(len(sent), 2)
            request = sent[0]
            self.assertEqual(request.method, "POST")
            self.assertNotIn(KEY, str(request.url))
            self.assertNotIn(KEY.encode(), request.content)
            self.assertNotIn(b"private", request.content)
            self.assertNotIn(b"V202", request.content)
            first, second = (json.loads(r.content) for r in sent)
            if profile.provider == "gemini":
                self.assertEqual(str(request.url), "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent")
                self.assertEqual(request.headers["x-goog-api-key"], KEY)
                self.assertEqual(first["contents"], [{"role": "user", "parts": [{"text": "帮忙计算"}]}])
                self.assertEqual(second["contents"][1]["role"], "model")
            else:
                self.assertEqual(str(request.url), "https://api.deepseek.com/chat/completions")
                self.assertEqual(request.headers["authorization"], "Bearer " + KEY)
                self.assertEqual(first["model"], profile.model)
                self.assertEqual(first["messages"][-1], {"role": "user", "content": "帮忙计算"})
                self.assertEqual(second["messages"][2]["role"], "assistant")

    async def test_errors_and_redirects_never_echo_secrets(self):
        for response in (
            httpx.Response(307, headers={"Location": "https://example.invalid/"}, text=KEY),
            httpx.Response(401, text=KEY), httpx.Response(200, text=KEY),
            reply(DEEPSEEK, KEY), httpx.Response(200, json={"choices": []}),
            httpx.Response(200, json={"choices": [{"finish_reason": "length", "message": {"content": KEY}}]}),
        ):
            calls = []

            def handler(request):
                calls.append(request)
                return response

            agent = TextAPIAgent(DEEPSEEK, transport=httpx.MockTransport(handler))
            with self.assertRaises(BackendError) as caught:
                await agent.run(AgentRequest("session", "id", "question"), AsyncMock())
            self.assertNotIn(KEY, str(caught.exception))
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].url.host, "api.deepseek.com")
            await agent.aclose()

    async def test_cancel_running_request(self):
        started = asyncio.Event()

        async def handler(request):
            started.set()
            await asyncio.Future()

        agent = TextAPIAgent(GEMINI, transport=httpx.MockTransport(handler))
        task = asyncio.create_task(agent.run(AgentRequest("session", "work", "task"), AsyncMock()))
        await asyncio.wait_for(started.wait(), 2)
        await agent.aclose()
        self.assertTrue(task.cancelled())
