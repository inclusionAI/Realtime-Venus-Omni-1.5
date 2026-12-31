"""End-to-end native Harness regressions. No GPU, credentials or server."""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from harness.agents.contracts import AgentResult
from harness.core.bridge.runtime import VenusOmniAgentHarness
from harness.core.contracts.config import HarnessConfig, ResultManagementConfig, RuntimeConfig
from harness.core.contracts.models import BackendResponse
from harness.examples.demo import cases, demo_owner
from harness.examples.office import traces as office
from harness.examples.replay import DemoTokenizer, Replay, block
from harness.core.jobs.feedback import FeedbackConfig
from harness.protocol import Fact, ToolError, Traces, open_omni
from harness.protocol.parser import NativeProtocol

S = "<|speak|>"
L = "<|listen|>"
C = "<|chunk_eos|>"
E = "<|turn_eos|>"
I = "<|interrupt|>"
DESK = block("check_desk_availability", {"building_code": "A", "floor_code": "3"})
ASSETS = block("get_employee_assets", {"employee_id": "E001"})
TASK = block("ask_backend", {"task": "查一下设备领用流程。"})
PCM = bytes(16000)


def raw(name, arguments):
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


def owner_for(*, planner=None, agent=None, direct=None, config=None):
    return VenusOmniAgentHarness(
        direct,
        planner=planner,
        general_agent=agent,
        config=config or HarnessConfig(),
        feedback_config=FeedbackConfig(journal_path=":memory:"),
    )


class Contracts(unittest.TestCase):
    def setUp(self):
        self.tok = DemoTokenizer()
        self.protocol = NativeProtocol(self.tok)

    def read(self, text, **kw):
        return self.protocol.read(self.tok.encode(text), **kw)

    def test_effective_list(self):
        enabled = office.registry(allow={"get_employee_assets"}, ask_backend=True)
        self.assertEqual(enabled.names, ("get_employee_assets",))
        prompt = enabled.system("zh")
        self.assertIn("Streaming unit duration: 500 ms.", prompt)
        self.assertIn("employee_id*:str", prompt)
        self.assertNotIn("get_asset_record", prompt)
        self.assertNotIn("ask_backend", prompt)
        self.assertIn("No tools available.", office.registry(allow=[]).system("zh"))
        with self.assertRaises(ValueError):
            enabled.parse(raw("get_asset_record", {"asset_tag": "V202"}))
        self.assertEqual(
            office.registry(allow={"ask_backend"}, ask_backend=True).names,
            ("ask_backend",),
        )

    def test_registration_and_freeze(self):
        traces = Traces()
        snap = traces.registry()

        @traces.trace
        def score(
            item: str, count: int = 3, *, active: bool = False, weight: float = 0.4
        ):
            return item

        self.assertEqual(snap.names, ())
        reg = traces.registry()
        self.assertIn("count:int", reg.system("en"))
        self.assertEqual(
            reg.parse(raw("score", {"item": " x "})).arguments, {"item": "x"}
        )
        with self.assertRaises(ValueError):
            traces.trace(score)
        with self.assertRaises(ValueError):
            traces.trace(score, name="ask_backend")
        with self.assertRaises(ValueError):
            traces.trace(score, name="write", read_only=False)
        with self.assertRaises(ValueError):
            traces.trace(score, name="zero", timeout_s=0)
        with self.assertRaises(TypeError):
            traces.trace(lambda x: x)
        for field, value in [
            ("count", True),
            ("count", "2"),
            ("active", 1),
            ("weight", True),
            ("x", 1),
        ]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                reg.parse(raw("score", {"item": "x", field: value}))

    def test_both_argument_encodings(self):
        registry = office.registry(ask_backend=True)
        for args in ({"task": "实际问题"}, '{"task":"实际问题"}'):
            self.assertEqual(
                registry.parse(raw("ask_backend", args)).arguments, {"task": "实际问题"}
            )

    def test_reject_malformed_private_payloads(self):
        reg = office.registry(ask_backend=True)
        items = [
            "帮我查一下",
            "{}",
            "[]",
            "null",
            '{"name":"ask_backend","name":"get_asset_record","arguments":{"asset_tag":"V202"}}',
            '{"name":"ask_backend","arguments":{"task":"1","task":"2"}}',
            '{"name":"ask_backend","arguments":{"task":"1"},"extra":true}',
            '{"name":"ask_backend","arguments":{"task":1e9999}}',
            raw("ask_backend", '{"task":"1","task":"2"}'),
            raw("ask_backend", '{"task":NaN}'),
            raw("ask_backend", json.dumps(json.dumps({"task": "1"}))),
            raw("unknown", {}),
            raw("get_employee_assets", {}),
            raw("ask_backend", {"task": "\ud800"}),
            raw("ask_backend", {"task": " "}),
            raw("ask_backend", {"task": "X<|listen|>"}),
            raw("ask_backend", {"task": "</delegate>"}),
            raw("ask_backend", {"task": 123}),
            raw("ask_backend", {"task": "x" * 4300}),
            raw("ask_backend", {"task": "x", "workspace": "file"}),
        ]
        for item in items:
            with self.subTest(item=ascii(item)[:80]), self.assertRaises(ValueError):
                reg.parse(item)

    def test_token_boundaries_across_units(self):
        unit = self.read(S + "好。" + DESK[:20] + C)
        self.assertTrue(unit.opened)
        self.assertEqual(self.tok.decode(unit.public_ids), "好。")
        self.assertEqual(unit.blocks, ())
        self.assertTrue(self.protocol.busy)
        unit = self.read(S + DESK[20:] + ASSETS + E + C)
        self.assertEqual(unit.offsets[0], 3)
        self.assertLess(*unit.offsets)
        self.assertTrue(unit.ended)
        self.assertFalse(self.protocol.busy)
        self.assertEqual(
            [json.loads(s)["name"] for s in unit.blocks],
            ["check_desk_availability", "get_employee_assets"],
        )
        self.assertFalse(unit.public_ids)

    def test_empty_tokenizer_and_missing_boundaries(self):
        with self.assertRaises(ValueError):
            self.protocol.read([])
        self.tok.tags.pop("<delegate>")
        with self.assertRaises(ValueError):
            NativeProtocol(self.tok)

    def test_private_tags_never_dispatch_or_speak(self):
        for tag in ("think", "backend", "tool_response", "tool_call"):
            self.assertFalse(self.read(f"<{tag}>私有" + ASSETS + C).blocks)
            unit = self.read(S + "内容" + f"</{tag}>公开" + E)
            self.assertFalse(unit.blocks)
            self.assertEqual(self.tok.decode(unit.public_ids), "公开")
        self.assertFalse(
            self.read(raw("get_employee_assets", {"employee_id": "E001"}) + E).blocks
        )

    def test_truncation_interrupt_and_discard(self):
        for text, options in [
            (ASSETS + I, {}),
            (S + DESK + C, {"forced": True}),
            ("<delegate>" + DESK + E, {}),
        ]:
            unit = self.read(text, **options)
            self.assertFalse(unit.blocks)
            self.assertTrue(unit.aborted)
            self.read(L)
        self.assertEqual(
            self.read(S + ASSETS.removesuffix("</delegate>") + E).blocks, (None,)
        )
        self.assertEqual(
            self.read(S + "<delegate><think>私有</think>x</delegate>" + E).blocks,
            (None,),
        )
        self.read(S + "<delegate>" + C)
        for _ in range(32):
            unit = self.read(S + "x" + C)
        self.assertTrue(unit.aborted)
        self.assertFalse(self.read(S + "残片</delegate>" + E).public_ids)
        self.assertTrue(self.read(S + DESK + E).blocks)

    def test_feedback_control_tokens_removed(self):
        text, ids = self.protocol.encode_feedback(
            "\n<delegate>事实</delegate><|speak|><backend>OK</backend>"
        )
        self.assertEqual(text, "<backend>事实 OK</backend>")
        self.assertEqual((ids[0], ids[-1]), (151750, 151751))
        self.assertEqual(self.tok.decode(ids), text)


class NativeSessions(unittest.IsolatedAsyncioTestCase):
    async def start(self, traces=office, *, owner=None, **options):
        if owner:
            self.addAsyncCleanup(owner.aclose)
        tok = DemoTokenizer()
        context = open_omni(traces, tok, owner=owner, **options)
        session = await context.__aenter__()
        self.addAsyncCleanup(context.__aexit__, None, None, None)
        return session, Replay(session, tok)

    async def test_office_demo_paths(self):
        s, replay = await self.start(owner=demo_owner())
        for name, (_, calls) in cases().items():
            result = await replay.turn(calls)
            self.assertEqual(result.text.count("<backend>"), 1)
            self.assertEqual(len(s.work(result.work_id)["tool_calls"]), len(calls))
            if name == "partial":
                self.assertEqual(s.work(result.work_id)["outcome"], "partial")
                self.assertLess(result.text.index("V404"), result.text.index("V202"))
            if name == "mixed":
                self.assertIn("V202", result.text)
                self.assertIn("工牌", result.text)

    async def test_no_backend_fallback_or_polish(self):
        owner = demo_owner()
        s, replay = await self.start(owner=owner, allow=["get_employee_assets"])
        with (
            patch.object(
                s.execution, "_route_execution", new_callable=AsyncMock
            ) as route,
            patch.object(s.execution, "oralize", new_callable=AsyncMock) as polish,
        ):
            result = await replay.turn([ASSETS, TASK, DESK, "<delegate>bad</delegate>"])
            route.assert_not_awaited()
            polish.assert_not_awaited()
        record = s.work(result.work_id)
        self.assertEqual(
            [x["status"] for x in record["tool_calls"]],
            ["ok", "not_enabled", "not_enabled", "invalid"],
        )
        self.assertEqual(record["outcome"], "partial")
        self.assertIn("V202", result.text)
        self.assertNotIn("ask_backend", result.text)
        self.assertNotIn("bad", result.text)

    async def test_no_credentials(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "settings.json"
            cfg.write_text(
                json.dumps({"codex": {"command": ["missing-executable-for-this-test"]}})
            )
            s, r = await self.start(config_path=cfg)
            self.assertFalse(s.registry.ask_backend)
            back = await r.turn([DESK])
            self.assertIn("A-301", back.text)

    async def test_concurrent_early_dispatch_order_replay_and_result_once(self):
        traces = Traces()
        seen = []
        unblock = asyncio.Event()
        finished = asyncio.Event()

        @traces.trace
        async def lookup(item: int):
            seen.append(item)
            if item == 1:
                await unblock.wait()
            if len(seen) == 4:
                finished.set()
            return f"第{item}项。"

        s, r = await self.start(traces)
        calls = [
            block("lookup", {"item": i}, as_string=(i % 2 == 1)) for i in range(1, 5)
        ]
        for i, text in enumerate(calls):
            back, out = await r.unit(S + text + C)
            self.assertIsNone(back)
            self.assertFalse(out.work_id)
            self.assertFalse(
                (await s.finish_unit(i, r.tok.encode(S + text + C))).work_id
            )
        await asyncio.wait_for(finished.wait(), 2)
        self.assertEqual(seen, [1, 2, 3, 4])
        unblock.set()
        _, out = await r.unit(S + E + C)
        self.assertEqual(len(out.work_ids), 1)
        await s.wait_ready()
        back, _ = await r.unit(L)
        self.assertIsNone(back)
        back, _ = await r.unit(L, pcm=b"\x01\x20" * 8000)
        self.assertIsNone(back)
        back, _ = await r.unit(L)
        self.assertEqual(
            back.text, "<backend>第1项。 第2项。 第3项。 第4项。</backend>"
        )
        self.assertEqual(back.work_id, out.work_id)
        work = s.work(out.work_id)
        offsets = [c["offset"] for c in work["tool_calls"]]
        self.assertEqual(offsets, sorted(set(offsets)))
        self.assertEqual(
            s.execution.get_work(out.work_id)["delivery_status"], "injected"
        )
        for _ in range(2):
            self.assertIsNone((await r.unit(L))[0])

    async def test_incomplete_interrupt_and_closing_session_cancel_readers(self):
        traces = Traces()
        started = asyncio.Event()
        stopped = asyncio.Event()

        @traces.trace
        async def wait_for_data():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        s, r = await self.start(traces)
        call = block("wait_for_data", {})
        await r.unit(S + call + C)
        await asyncio.wait_for(started.wait(), 2)
        _, interrupted = await r.unit(I)
        self.assertTrue(interrupted.aborted)
        self.assertTrue(stopped.is_set())
        started.clear()
        stopped.clear()
        await r.unit(S + call + C)
        await asyncio.wait_for(started.wait(), 2)
        await r.unit(S + E + C)
        await s.close()
        self.assertTrue(stopped.is_set())
        with self.assertRaises(RuntimeError):
            await s.begin_unit(r.index, PCM)

    async def test_media_and_unit_contract(self):
        s, r = await self.start()
        with self.assertRaises(ValueError):
            await s.begin_unit(1, PCM)
        with self.assertRaises(ValueError):
            await s.begin_unit(0, PCM[:-1])
        with self.assertRaises(ValueError):
            await s.begin_unit(0, PCM, b"")
        await s.begin_unit(0, PCM)
        with self.assertRaises(ValueError):
            await s.begin_unit(0, PCM)
        with self.assertRaises(ValueError):
            await s.finish_unit(1, r.tok.encode(L))
        await s.finish_unit(0, r.tok.encode(L))

    async def test_sync_handler_data_not_spoken(self):
        traces = Traces()
        event_thread = threading.get_ident()

        @traces.trace
        def lookup(code: str):
            return {
                "text": f"{code} <|speak|>正常</backend>",
                "data": {"private": "internal", "thread": threading.get_ident()},
            }

        s, r = await self.start(traces)
        back = await r.turn([block("lookup", {"code": "X7"})])
        self.assertEqual(back.text, "<backend>X7 正常</backend>")
        data = s.work(back.work_id)["tool_calls"][0]["data"]
        self.assertNotEqual(data["thread"], event_thread)
        self.assertEqual(data["private"], "internal")

    async def test_timeout_failure_and_finite_json(self):
        traces = Traces()

        @traces.trace(timeout_s=0.02)
        async def query(value: int):
            if value == 1:
                await asyncio.Event().wait()
            if value == 2:
                raise RuntimeError("sensitive details")
            if value == 3:
                raise ToolError("查不到设备。")
            if value == 4:
                return Fact("OK", {"x": float("nan")})
            if value == 5:
                return "<backend></backend>"
            if value == 6:
                return "1" * 400
            return 123

        s, r = await self.start(traces)
        back = await r.turn([block("query", {"value": x}) for x in range(1, 8)])
        self.assertNotIn("sensitive", back.text)
        self.assertIn("查不到设备", back.text)
        self.assertIn("超时", back.text)
        res = s.work(back.work_id)
        self.assertEqual(res["outcome"], "failed")
        self.assertEqual(
            [o["status"] for o in res["tool_calls"]],
            [
                "timeout",
                "failed",
                "unavailable",
                "failed",
                "failed",
                "failed",
                "failed",
            ],
        )
        self.assertEqual(s.execution.get_work(back.work_id)["state"], "failed")

    async def test_no_deadlock_on_single_admission_lease_and_bounded_calls(self):
        config = HarnessConfig(
            runtime=RuntimeConfig(max_concurrent_delegate_requests=1)
        )
        s, r = await self.start(owner=owner_for(config=config))
        back = await r.turn([ASSETS] * 11)
        calls = s.work(back.work_id)["tool_calls"]
        self.assertEqual(len(calls), 9)
        self.assertEqual(calls[-1]["status"], "limit")
        self.assertEqual(sum(c["status"] == "ok" for c in calls), 8)
        self.assertEqual(back.text.count("V202"), 8)

    async def test_multiple_sessions_cannot_read_each_others_work(self):
        owner = demo_owner()
        s, r = await self.start(owner=owner, session_id="first")
        async with open_omni(
            office, DemoTokenizer(), owner=owner, session_id="second"
        ) as other:
            a, b = await asyncio.gather(
                r.turn([ASSETS]), Replay(other, other.protocol.tok).turn([DESK])
            )
            self.assertNotEqual(a.work_id, b.work_id)
            self.assertNotIn("V202", b.text)
            with self.assertRaises(ValueError):
                other.work(a.work_id)
            with self.assertRaises(ValueError):
                s.work(b.work_id)

    async def test_related_mixed_turn_routes_only_task_and_reuses_fact(self):
        owner = demo_owner()
        s, r = await self.start(owner=owner)
        text = "根据 E001 的设备清单说明领用流程。"
        task = block("ask_backend", {"task": text}, as_string=True)
        with patch.object(
            s.execution._planner,
            "route_capability",
            wraps=s.execution._planner.route_capability,
        ) as route:
            back = await r.turn([task, ASSETS, task])
            self.assertEqual(route.await_count, 1)
            self.assertEqual(route.await_args.args[0], text)
            self.assertNotIn("V202", str(route.await_args.kwargs))
        self.assertIn("工牌", back.text)
        self.assertEqual(back.text.count("V202"), 1)
        records = s.work(back.work_id)["tool_calls"]
        self.assertEqual(
            [c["status"] for c in records], ["delegated", "ok", "duplicate"]
        )

    async def test_unrelated_tasks_are_isolated(self):
        s, r = await self.start(owner=demo_owner())
        _, out = await r.unit(S + TASK + ASSETS + E)
        self.assertEqual(len(out.work_ids), 2)
        await r.unit(L)
        results = {}
        for _ in range(2):
            await s.wait_ready()
            back, _ = await r.unit(L)
            results[back.work_id] = back.text
        policy, assets = [results[k] for k in out.work_ids]
        self.assertIn("工牌", policy)
        self.assertNotIn("E001", policy)
        self.assertIn("V202", assets)
        self.assertNotIn("工牌", assets)

    async def test_explicit_equivalence_avoids_second_call(self):
        traces = Traces()

        @traces.trace(answers_task=lambda args, t: t == "查询" + args["code"])
        async def lookup(code: str):
            return f"{code}在库。"

        s, r = await self.start(traces, owner=demo_owner())
        with patch.object(
            s.execution, "_route_execution", new_callable=AsyncMock
        ) as route:
            response = await r.turn(
                [
                    block("lookup", {"code": "X2"}),
                    block("ask_backend", {"task": "查询X2"}),
                ]
            )
            route.assert_not_called()
        self.assertEqual(s.work(response.work_id)["tool_calls"][1]["status"], "covered")

    async def test_analysis_failure_does_not_erase_query(self):
        class FailedPlanner:
            async def route_capability(self, *args, **kwargs):
                raise ValueError("internal-failure")

        s, r = await self.start(owner=owner_for(planner=FailedPlanner()))
        back = await r.turn(cases()["mixed"][1])
        self.assertIn("后台任务未完成", back.text)
        self.assertIn("V202", back.text)
        self.assertNotIn("internal-failure", back.text)
        self.assertEqual(s.work(back.work_id)["outcome"], "partial")
        self.assertEqual(s.work(back.work_id)["tool_calls"][1]["status"], "failed")

    async def test_snapshot_at_first_opening_not_last_media(self):
        planner = AsyncMock()
        planner.route_capability.return_value = {
            "capability": "multimodal",
            "arguments": {},
        }
        direct = AsyncMock()
        direct.supported_operations = None
        direct.execute.return_value = BackendResponse(
            "已经看过了。", "vision", "demo", 1
        )
        s, r = await self.start(owner=owner_for(planner=planner, direct=direct))
        call = block("ask_backend", {"task": "看图。"})
        await r.unit(S + call[:23] + C, frame=b"opening")
        await r.unit(S + call[23:] + C, frame=b"late")
        _, out = await r.unit(S + E, frame=b"latest")
        await r.unit(L)
        await s.wait_ready()
        back, _ = await r.unit(L)
        self.assertEqual(back.work_id, out.work_id)
        self.assertIn("已经看过", back.text)
        req, context = direct.execute.await_args.args
        self.assertEqual(req.query, "看图。")
        self.assertIsNone(req.tool_batch)
        self.assertEqual([x.data for x in context.snapshot.video_frames], [b"opening"])
        self.assertEqual(len(context.snapshot.audio_chunks), 1)
        direct.oralize.assert_not_awaited()

    async def test_general_gets_task_only(self):
        planner = AsyncMock()
        planner.route_capability.return_value = {
            "capability": "general",
            "arguments": {"input_mode": "text"},
        }
        agent = AsyncMock(spec=["run", "aclose"])
        agent.run = AsyncMock()
        agent.aclose = AsyncMock()
        agent.run.return_value = AgentResult("completed", "文档已整理。")
        s, r = await self.start(owner=owner_for(planner=planner, agent=agent))
        back = await r.turn([block("ask_backend", {"task": "整理文档。"})])
        self.assertIn("文档已整理", back.text)
        self.assertEqual(agent.run.await_count, 1)
        self.assertEqual(agent.run.await_args.args[0].objective, "整理文档。")
        self.assertTrue(s.work(back.work_id))

    async def test_progress_query_does_not_start_agent(self):
        planner = AsyncMock()
        planner.route_capability.return_value = {
            "capability": "progress_query",
            "arguments": {"resolution": "not_found"},
        }
        direct = AsyncMock()
        direct.supported_operations = None
        direct.oralize.return_value = BackendResponse(
            "请问是哪一份文档？", "progress", "demo", 0
        )
        agent = AsyncMock(spec=["run", "aclose"])
        agent.run = AsyncMock()
        agent.aclose = AsyncMock()
        _, r = await self.start(
            owner=owner_for(planner=planner, direct=direct, agent=agent)
        )
        back = await r.turn([block("ask_backend", {"task": "文档进度如何？"})])
        self.assertEqual(back.text, "<backend>请问是哪一份文档？</backend>")
        agent.run.assert_not_awaited()
        direct.oralize.assert_awaited_once()
        self.assertIsNone(direct.oralize.await_args.args[0].tool_batch)

    async def test_stale_reserved_before_speech_is_not_injected(self):
        s, r = await self.start()
        _, out = await r.unit(S + ASSETS + E)
        await r.unit(L)
        await s.wait_ready()
        with patch("harness.protocol.session.now_ms", return_value=10**15):
            self.assertIsNone((await r.unit(L))[0])
        self.assertEqual(
            s.execution.get_work(out.work_id)["delivery_status"], "superseded"
        )
        self.assertIsNone((await r.unit(L))[0])

    async def test_result_gate_released_after_injection(self):
        gate = ResultManagementConfig(
            enabled=True,
            initial_silence_ms=0,
            min_silence_ms=0,
            manager_tick_ms=10,
            frontend_reaction_timeout_ms=30000,
        )
        s, r = await self.start(
            owner=owner_for(config=replace(HarnessConfig(), result_management=gate))
        )
        for _ in range(2):
            back = await r.turn([DESK], timeout=2)
            self.assertIn("A-301", back.text)
            self.assertEqual(
                s.execution.get_work(back.work_id)["delivery_status"], "injected"
            )

    async def test_disabled_capability_never_starts_early_reader(self):
        from harness.core.contracts.config import OperationCapability
        from harness.core.contracts.models import DelegateOperation

        traces = Traces()
        seen = []

        @traces.trace
        async def service():
            seen.append(True)
            return "ok"

        no_api = HarnessConfig(
            capabilities={DelegateOperation.ANSWER: OperationCapability(enabled=False)}
        )
        s, r = await self.start(traces, owner=owner_for(config=no_api))
        self.assertFalse(s.registry.names)
        await r.unit(S + block("service", {}) + C)
        await asyncio.sleep(0.01)
        self.assertFalse(seen)
        await r.unit(I)

    async def test_invalid_tool_and_backend_failure_keep_status(self):
        s, r = await self.start(owner=demo_owner())
        with self.assertLogs("harness.bridge.execution", level="ERROR"):
            back = await r.turn([block("ask_backend", {"task": "没有这个流程"})])
        self.assertEqual(s.work(back.work_id)["outcome"], "failed")
        self.assertEqual(s.work(back.work_id)["tool_calls"][0]["status"], "failed")
        self.assertNotIn("ValueError", back.text)

    async def test_native_ttl_does_not_inherit_legacy_extension(self):
        config = HarnessConfig()
        config = replace(
            config, delegate=replace(config.delegate, result_ttl_ms=10_000)
        )
        s, r = await self.start(owner=owner_for(config=config))
        await r.unit(S + ASSETS + E)
        await r.unit(L)
        await s.wait_ready()
        result = s._receiver.result()
        self.assertEqual(result.expires_at_ms - result.created_at_ms, 10_000)
        self.assertTrue(result.metadata["native_feedback"])

    async def test_embedded_protocol_token_does_not_repair_invalid_json(self):
        s, r = await self.start()
        malformed = DESK.replace("building_code", "build" + S + "ing_code")
        response = await r.turn([malformed])
        self.assertEqual(s.work(response.work_id)["tool_calls"][0]["status"], "invalid")
        self.assertNotIn("A-301", response.text)
