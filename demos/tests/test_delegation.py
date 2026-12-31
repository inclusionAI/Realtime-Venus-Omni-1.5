"""Exercise PA session registration and local consent without a socket, GPU or CLI."""

import asyncio
import base64
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient

from demos.model import daily_link
from demos.server.app import create_app
from demos.server.host import LocalAgent
from harness.examples.replay import DemoTokenizer, block
from harness.tools.registry import UnavailableTool


DIRECT = ["get_exchange_rate", "check_workday"]
ORIGIN = {"origin": "http://testserver"}
EXE = "/mock/bin/codex"
# Supplied PA text, with the final newline removed and just the contents of
# <tools> emptied. The default identity and every other byte are fixed.
PA_SHA256 = "7e3badcc816ef9446089a304ff517dc3fcfb805192586e1510a286217d0880d6"
# Four-mode preview with compact PA descriptions, sorted object keys and ordered lists.
CATALOG_SHA256 = "af4070469bb036c057a14ed38fed358243f268e23508a4d41e5ec522eb347754"


def assert_pa_tools(case, prompt):
    """Check the supplied PA independently of the renderer and return its functions."""
    before, rest = prompt.split("<tools>")
    body, after = rest.split("</tools>")
    fixed = before + "<tools></tools>" + after
    case.assertEqual(hashlib.sha256(fixed.encode()).hexdigest(), PA_SHA256)
    entries = json.loads(body)
    if not entries:
        case.assertEqual(body, "\n[]\n")
    for entry in entries:
        case.assertEqual(set(entry), {"type", "function"})
        case.assertEqual(entry["type"], "function")
    return [entry["function"] for entry in entries]


class ChatOnlyTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_agent_keeps_the_pa_but_disables_all_tools(self):
        self.assertEqual(daily_link.names(False), ())
        async with daily_link.connect(SimpleNamespace(harness_data=None), DemoTokenizer()) as link:
            registry = link.session.registry
            self.assertEqual(registry.names, ())
            self.assertFalse(registry.ask_backend)
            self.assertEqual(link.tool_definitions, [])
            self.assertEqual(link.prompt, daily_link.describe())
            self.assertEqual(link.prompt, daily_link.system_prompt(registry))
            self.assertIn("ask_backend", link.prompt)
            self.assertEqual(assert_pa_tools(self, link.prompt), [])
            for name in DIRECT + ["ask_backend"]:
                with self.assertRaises(UnavailableTool):
                    registry.parse(json.dumps({"name": name, "arguments": {}}))

    async def test_disabled_spans_are_private_and_create_no_work(self):
        tokenizer = DemoTokenizer()
        events = asyncio.Queue()
        async with daily_link.connect(SimpleNamespace(harness_data=None), tokenizer) as link:
            for index, name in enumerate(["check_workday", "ask_backend"]):
                args = {"date": "明天"} if index == 0 else {"task": "测试"}
                text = "<|speak|>" + block(name, args) + "<|turn_eos|>"
                chunk = SimpleNamespace(token_ids=tokenizer.encode(text), calls=[{"request_id": str(index)}])
                self.assertIsNone(await link.before(index, bytes(16000), None))
                result = await link.after(index, {"native": chunk}, events)
                self.assertEqual(result.public_ids, ())
                self.assertEqual(result.work_ids, ())
                self.assertFalse(link.pending)
                self.assertTrue(events.empty())


class PromptRecorder:
    def __init__(self):
        self.tokenizer = DemoTokenizer()
        self.prompts = []

    def begin(self, video, prompt, emit):
        self.prompts.append(prompt)
        self.digest = hashlib.sha256(prompt.encode()).hexdigest()

    def finish(self, abort):
        pass


class DelegationTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.agent = LocalAgent(root / "workspace", root, environ={})
        self.which = stack.enter_context(patch("shutil.which", return_value=EXE))
        self.login = stack.enter_context(patch("subprocess.run"))
        self.login.return_value = subprocess.CompletedProcess(
            [EXE, "login", "status"], 0, stdout=b"", stderr=b"Logged in using ChatGPT"
        )
        stack.enter_context(patch("asyncio.create_subprocess_exec",
                                  side_effect=AssertionError("unexpected agent process")))
        self.model = PromptRecorder()
        cfg = SimpleNamespace(harness=True, agent=self.agent, runtime=root,
                              trace=False, harness_data=None)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.client = stack.enter_context(TestClient(create_app(cfg, self.model, pool)))

    def status(self):
        response = self.client.get("/api/status?codex=1", headers=ORIGIN)
        self.assertEqual(response.status_code, 200)
        self.assertIn("no-store", response.headers["cache-control"])
        return response.json()

    def assert_session(self, enabled, name="codex", token=None):
        expected = DIRECT + ["ask_backend"] if enabled else []
        params = {}
        path = "/ws"
        if enabled:
            ticket = self.status()["delegate_ticket"]
            params["subprotocols"] = ["venus-v1", "venus." + ticket]
            if token:
                params["subprotocols"].append("provider." + token)
            path += "?agent=" + name
        # Starlette adds the negotiated protocol to the supplied headers in place.
        with self.client.websocket_connect(path, headers=ORIGIN.copy(), **params) as ws:
            ready = ws.receive_json()
            self.assertEqual(ready["type"], "ready")
            self.assertEqual(ready["tools"], expected)
            self.assertEqual(ready["agent"], name if enabled else "")
            if enabled:
                self.assertEqual(ws.accepted_subprotocol, "venus-v1")
                self.assertNotIn(ticket, json.dumps(ready))
            status = self.status()
            self.assertEqual(status["tools"], expected)
            for key in ("tool_display", "tool_execution", "delegate_allowed"):
                self.assertEqual(status[key], enabled)
            self.assertEqual(status["prompt_sha256"], self.model.digest)
            self.assertEqual(ready["prompt_sha256"], self.model.digest)
            tools = assert_pa_tools(self, self.model.prompts[-1])
            self.assertEqual([tool["name"] for tool in tools], expected)
            self.assertEqual(ready["tool_definitions"], tools)
            self.assertEqual(ready["tool_definitions"], daily_link.tool_catalog()[name if enabled else "direct"])
            if enabled:
                self.assertEqual(tools[-1]["parameters"]["required"], ["task"])
            ws.send_json({"type": "stop_session"})
            with self.assertRaises(WebSocketDisconnect) as closed:
                ws.receive_json()
            self.assertEqual(closed.exception.code, 1000)

    def refused(self, protocols, *, headers=ORIGIN, path="/ws?agent=codex"):
        with self.client.websocket_connect(path, headers=headers.copy(), subprotocols=protocols) as ws:
            self.assertEqual(ws.receive_json(), {"type": "fatal_error", "code": "agent_unavailable"})
            with self.assertRaises(WebSocketDisconnect) as closed:
                ws.receive_json()
            self.assertEqual(closed.exception.code, 1008)
        self.assertFalse(self.client.get("/health").json()["busy"])
        self.assertFalse(self.model.prompts)

    def test_frame_grant_binds_only_one_authorized_visual_session(self):
        protocols = ["venus-v1", "venus." + self.status()["delegate_ticket"]]
        camera = "/ws?agent=codex&mode=camera"
        for path, granted in (
            (camera, False),
            (camera + "&share_frames=1", True),
            (camera, False),
            ("/ws?agent=codex&mode=file&source=video&share_frames=1", True),
        ):
            with self.client.websocket_connect(path, headers=ORIGIN.copy(), subprotocols=protocols) as ws:
                ready = ws.receive_json()
                self.assertEqual(ready["type"], "ready")
                self.assertIs(ready["share_frames"], granted)
                ws.send_json({"type": "stop_session"})
                with self.assertRaises(WebSocketDisconnect):
                    ws.receive_json()
        for invalid in (
            "/ws?mode=camera&share_frames=1",
            "/ws?agent=codex&share_frames=1",
            "/ws?mode=camera&agent=gemini&share_frames=1",
            camera + "&share_frames=true",
            camera + "&share_frames=1&share_frames=1",
        ):
            with self.assertRaises(WebSocketDisconnect) as closed:
                with self.client.websocket_connect(invalid, headers=ORIGIN.copy(), subprotocols=protocols):
                    self.fail("unexpected grant")
            self.assertEqual(closed.exception.code, 1008)
        self.assertEqual(len(self.model.prompts), 4)

    def test_preview_matches_the_chat_and_enabled_prompts(self):
        token = self.configure("gemini", {"api_key": "private-example-A", "model": "gemini-private-example"})
        with (
            patch.object(self.agent, "status", side_effect=AssertionError("agent probe")),
            patch.object(self.model, "probe", create=True, side_effect=AssertionError("model probe")),
            patch("httpx.AsyncClient.send", side_effect=AssertionError("outbound network")),
            patch.object(daily_link, "connect", side_effect=AssertionError("agent connection")),
        ):
            response = self.client.get("/api/tools", headers=ORIGIN)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(self.client.get("/api/tools").json(), response.json())
        self.assertIn("no-store", response.headers["cache-control"])
        for private in (self.agent.ticket, token, "private-example", str(self.agent.workspace)):
            self.assertNotIn(private, response.text)
        self.which.assert_not_called()
        self.login.assert_not_called()
        self.assertFalse(self.model.prompts)
        modes = response.json()
        self.assertEqual(list(modes), ["direct", "codex", "gemini", "deepseek"])
        for mode, items in modes.items():
            with self.subTest(mode=mode):
                prompt = daily_link.describe("" if mode == "direct" else mode)
                self.assertEqual(assert_pa_tools(self, prompt), items)
                expected = [] if mode == "direct" else DIRECT + ["ask_backend"]
                self.assertEqual([item["name"] for item in items], expected)
                for item in items:
                    self.assertEqual(set(item), {"name", "description", "parameters"})
        encoded = json.dumps(modes, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        self.assertEqual(hashlib.sha256(encoded.encode()).hexdigest(), CATALOG_SHA256)

    def test_cross_origin_cannot_preview_tools(self):
        for headers in ({"origin": "https://outside.invalid"}, {"origin": "https://testserver"},
                        {"origin": "null"}, {"sec-fetch-site": "cross-site"}):
            response = self.client.get("/api/tools", headers=headers)
            self.assertEqual(response.status_code, 403)
            self.assertNotIn("get_exchange_rate", response.text)
        self.login.assert_not_called()

    def test_assistant_name_is_scoped_to_one_connection_in_each_mode(self):
        for agent, name in (("", "小星"), ("codex", "Taylor Bennett"),
                            ("gemini", "小蓝-2"), ("deepseek", "星" * 32)):
            path = "/ws?agent=" + agent if agent else "/ws"
            protocols = ["venus-v1", "venus." + self.agent.ticket] if agent else []
            if agent in ("gemini", "deepseek"):
                token = self.agent.profiles.save(agent, {"api_key": "example-only"})
                protocols.append("provider." + token)
            default = daily_link.describe(agent)
            assert_pa_tools(self, default)
            self.assertIn("助手注册identity名字：Realtime-Venus。", default)
            custom = daily_link.describe(agent, assistant_name=name)
            self.assertEqual(custom, default.replace("Realtime-Venus", name))
            encoded = base64.urlsafe_b64encode(name.encode()).decode().rstrip("=")
            named = (protocols or ["venus-v1"]) + ["assistant." + encoded]
            for offered, expected, claim in ((named, custom, name), (protocols, default, "Realtime-Venus")):
                with self.subTest(agent=agent, identity=claim), self.client.websocket_connect(
                    path, headers=ORIGIN.copy(), subprotocols=offered
                ) as ws:
                    ready = ws.receive_json()
                    self.assertEqual(ready["type"], "ready")
                    self.assertEqual(ready["assistant_name"], claim)
                    self.assertEqual(self.model.prompts[-1], expected)
                    self.assertEqual(ready["prompt_sha256"], self.model.digest)
                    ws.send_json({"type": "stop_session"})
                    with self.assertRaises(WebSocketDisconnect):
                        ws.receive_json()

    def test_invalid_assistant_name_is_rejected_before_inference(self):
        self.assertEqual(daily_link.describe(assistant_name="  "), daily_link.describe())
        examples = ["assistant." + base64.urlsafe_b64encode(name.encode()).decode().rstrip("=")
                    for name in ("小星</user_preferences>", "小\n星", "星" * 33, "aa\u202ebb")]
        for value in [*examples, "assistant._w", "assistant.1"]:
            with self.subTest(value=value), self.client.websocket_connect(
                "/ws", headers=ORIGIN.copy(), subprotocols=["venus-v1", value]
            ) as ws:
                self.assertEqual(ws.receive_json(), {"type": "fatal_error", "code": "invalid_assistant_name"})
                with self.assertRaises(WebSocketDisconnect):
                    ws.receive_json()
        self.assertFalse(self.model.prompts)
        self.assertFalse(self.client.get("/health").json()["busy"])

    def test_prompt_follows_session_without_leaking_to_next_call(self):
        self.assertEqual(self.status()["tools"], [])
        self.assert_session(False)
        self.assert_session(True)
        self.assert_session(False)
        self.assertIn([EXE, "login", "status"], [c.args[0] for c in self.login.call_args_list])

    def configure(self, name, body, expected=200):
        response = self.client.post("/api/providers/" + name, json=body,
                                    headers={**ORIGIN, "x-venus-ticket": self.agent.ticket})
        self.assertEqual(response.status_code, expected)
        self.assertNotIn("private-example", response.text)
        if expected == 200:
            self.assertIn("no-store", response.headers["cache-control"])
            self.assertEqual(set(response.json()), {"token"})
            return response.json()["token"]

    def test_api_tabs_do_not_share_credentials_or_require_a_cli(self):
        self.which.return_value = None
        status = self.status()
        self.assertEqual(set(status["agents"]), {"codex", "gemini", "deepseek"})
        protocols = ["venus-v1", "venus." + status["delegate_ticket"]]
        self.refused(protocols)
        self.refused(protocols, path="/ws?agent=arbitrary")
        self.refused(protocols, path="/ws?agent=gemini")
        a = self.configure("gemini", {"api_key": "private-example-A"})
        b = self.configure("gemini", {"api_key": "private-example-B"})
        self.assertNotEqual(a, b)
        self.configure("deepseek", {"token": a}, 400)
        self.refused(protocols + ["provider." + a], path="/ws?agent=deepseek")
        c = self.configure("gemini", {"model": "gemini-example", "token": a})
        self.refused(protocols + ["provider." + a], path="/ws?agent=gemini")
        self.assertNotIn("private-example", json.dumps(self.status()))
        self.assertFalse(self.status()["agents"]["gemini"]["configured"])
        self.assert_session(True, "gemini", c)
        self.assert_session(True, "gemini", b)
        self.assertIn("Gemini API", self.model.prompts[-1])
        self.assertNotIn("Codex", self.model.prompts[-1])
        self.assertNotIn("private-example", str(self.model.prompts))
        self.assert_session(False)
        self.login.assert_not_called()

    def test_server_key_reuse_and_expiry(self):
        from demos.server.providers import Profiles

        self.agent.profiles = Profiles({"DEEPSEEK_API_KEY": "private-example-server",
                                        "DEEPSEEK_MODEL": "deepseek-example"})
        settings = self.status()["agents"]["deepseek"]
        self.assertEqual(settings, {"configured": True, "model": "deepseek-example"})
        self.configure("gemini", {}, 400)
        with patch("demos.server.providers.monotonic", return_value=100):
            token = self.configure("deepseek", {"api_key": ""})
            self.assert_session(True, "deepseek", token)
            self.assertIn("DeepSeek API", self.model.prompts[-1])
            self.assertNotIn("private-example", str(self.model.prompts))
        with patch("demos.server.providers.monotonic", return_value=3701):
            self.assertIsNone(self.agent.profiles.resolve("deepseek", token))

    def test_provider_validation_does_not_echo_credentials(self):
        for name, params in [
            ("other", {}), ("codex", {}), ("gemini", {"model": "deepseek-example"}),
            ("deepseek", {"model": "deepseek-../unsafe"}),
            ("gemini", {"url": "https://example.invalid"}),
            ("gemini", {"token": []}), ("gemini", {"api_key": "private-example\n"}),
        ]:
            self.configure(name, {"api_key": "private-example", **params}, 400)
        url = "/api/providers/gemini"
        headers = {**ORIGIN, "x-venus-ticket": self.agent.ticket}
        for override in [dict(origin="http://other.invalid"), dict(origin=""),
                         {"x-venus-ticket": "invalid"}]:
            response = self.client.post(url, headers={**headers, **override}, json={})
            self.assertEqual(response.status_code, 403)
        self.configure("gemini", {"api_key": "a" * 9000}, 413)
        self.assertIsNone(self.client.get("/health").json()["delegate_ticket"])

    def test_missing_cli_blocks_delegation_only(self):
        self.which.return_value = None
        status = self.status()
        self.assertEqual(status["agents"]["codex"]["reason"], "not_installed")
        self.assertTrue(status["delegate_ticket"])
        self.login.assert_not_called()
        self.refused(["venus-v1", "venus." + self.agent.ticket])
        self.assert_session(False)

    def test_signout_invalidates_previous_authorization(self):
        ticket = self.status()["delegate_ticket"]
        self.login.return_value = subprocess.CompletedProcess(
            [], 1, stdout=b"", stderr=b"Not logged in"
        )
        self.refused(["venus-v1", "venus." + ticket])
        status = self.status()
        self.assertEqual(status["agents"]["codex"]["reason"], "signed_out")
        self.assertTrue(status["delegate_ticket"])

    def test_workspace_root_cannot_be_a_home_directory(self):
        with patch.object(Path, "home", return_value=self.agent.workspace):
            status = self.status()
        self.assertEqual(status["agents"]["codex"]["reason"], "workspace")
        self.assertTrue(status["delegate_ticket"])
        self.login.assert_not_called()

    def test_chat_and_api_use_no_codex_files(self):
        for route in ("/", "/api/status", "/health", "/api/tools"):
            self.assertEqual(self.client.get(route, headers=ORIGIN).status_code, 200)
        self.which.assert_not_called()
        self.login.assert_not_called()
        self.assert_session(False)
        token = self.configure("deepseek", {"api_key": "example-only"})
        self.assert_session(True, "deepseek", token)
        self.assertFalse(self.agent.workspace.exists())
        self.assertFalse(self.agent.path.exists())

    def test_home_is_portable_and_only_authorized_codex_creates_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "HOME": tmp, "USERPROFILE": tmp, "DEEPSEEK_API_KEY": "example-only",
        }):
            agent = LocalAgent(None, Path(tmp), environ={})
            state = agent.check_codex()
            self.assertTrue(state["ready"])
            self.assertEqual(state["workspace"], "~/Venus/Workspace")
            self.assertNotIn("DEEPSEEK_API_KEY", self.login.call_args.kwargs["env"])
            allowed, _ = asyncio.run(agent.authorize("codex", "wrong", ""))
            self.assertFalse(allowed)
            self.assertFalse((Path(tmp) / "Venus").exists())
            self.assertFalse(agent.path.exists())
            allowed, _ = asyncio.run(agent.authorize("codex", agent.ticket, ""))
            self.assertTrue(allowed)
            config = json.loads(agent.path.read_text())
            self.assertEqual(Path(config["workspace"]), Path(tmp).resolve() / "Venus/Workspace")
            self.assertFalse(config["codex"]["network_access"])
            self.assertTrue(agent.workspace.is_dir())
            if os.name == "posix":
                self.assertEqual(agent.workspace.stat().st_mode & 0o077, 0)
                self.assertEqual(agent.path.stat().st_mode & 0o077, 0)

    def test_login_failure_and_redirected_workspace_fail_closed(self):
        self.login.return_value = subprocess.CompletedProcess([], 1, b"", b"Not logged in")
        self.refused(["venus-v1", "venus." + self.agent.ticket])
        self.assertFalse(self.agent.workspace.exists())
        self.assertFalse(self.agent.path.exists())
        if os.name == "posix":
            self.agent.workspace.symlink_to(self.agent.workspace.parent, target_is_directory=True)
            self.assertEqual(self.agent.check_codex()["reason"], "workspace")
            self.assertFalse(self.agent.path.exists())

    def test_status_and_socket_reject_wrong_scheme_or_cross_site_fetch(self):
        for headers in ({"origin": "https://testserver"}, {"sec-fetch-site": "cross-site"},
                        {"origin": "null"}, {"origin": "http://testserver/other"}):
            response = self.client.get("/api/status", headers=headers)
            self.assertEqual(response.status_code, 403)
            self.assertNotIn(self.agent.ticket, response.text)
            with self.assertRaises(WebSocketDisconnect), self.client.websocket_connect(
                    "/ws", headers=headers.copy()):
                self.fail("unexpected connection")
        self.login.assert_not_called()

    def test_ticket_requires_explicit_protocol_and_origin(self):
        ticket = self.status()["delegate_ticket"]
        self.refused(["venus-v1", "venus.forged"])
        self.refused(["venus." + ticket])
        self.refused(["venus-v1"], path="/ws?agent=codex&ticket=" + ticket)
        self.refused(["venus-v1", "venus." + ticket], headers={})

    def test_cross_origin_cannot_get_ticket_or_delegate(self):
        other = {"origin": "https://outside.invalid"}
        response = self.client.get("/api/status", headers=other)
        self.assertEqual(response.status_code, 403)
        self.assertNotIn(self.agent.ticket, response.text)
        with (
            self.assertRaises(WebSocketDisconnect) as refused,
            self.client.websocket_connect(
                "/ws?agent=codex", headers=other,
                subprotocols=["venus-v1", "venus." + self.agent.ticket],
            ),
        ):
            self.fail("cross-origin connection accepted")
        self.assertEqual(refused.exception.code, 1008)
        self.assertFalse(self.model.prompts)
        self.login.assert_not_called()
