"""Local files and in-memory requests only. No provider process or network."""
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from harness.agents.app_server import AppServerError
from harness.agents.codex import CodexAgentProvider
from harness.agents.config import GeneralAgentConfig, codex_environment
from harness.agents.context import FrozenAgentContext
from harness.agents.contracts import AgentInput, AgentRequest, AgentResult
from harness.core.bridge.execution import AgentDelegateBackend
from harness.core.contracts.config import WorkspaceConfig
from harness.core.storage.private_files import private_output
from harness.core.storage.workspace import WorkspaceWriter, WorkspaceWriteError
from harness.core.jobs.faults import classify_fault
from harness.core.jobs.feedback import FeedbackConfig, WorkJournal
from harness.agents.llm.gemini import GeminiBackend
from harness.config.settings import HarnessSetup, template


class RuntimeSafety(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "workspace"
        self.workspace = self.root / "task"
        self.archive = self.root / "results" / "v1" / "artifacts"
        self.outside = self.base / "outside"
        self.outside.mkdir()
        self.request = AgentRequest("test", "job", "write", inputs=(AgentInput("a", b"data"),))

    def context(self, revision="v1"):
        return FrozenAgentContext(self.request, self.workspace,
                                  revision=revision, artifact_dir=self.archive)

    def backend(self):
        config = GeneralAgentConfig(workspace=str(self.root), sandbox="read-only", network_access=False)
        agent = CodexAgentProvider(config)
        backend = AgentDelegateBackend(None, general_agent=agent,
                                       feedback_config=FeedbackConfig(journal_path=":memory:"))
        self.addAsyncCleanup(backend.aclose)
        return agent, backend

    def test_private_files_and_stable_snapshot(self):
        context = self.context()
        source = Path(context.inputs["a"]["path"])
        self.assertEqual(source.read_bytes(), b"data")
        made = self.workspace / "result.txt"
        made.write_bytes(b"x" * (2**20 + 1))
        result = context.artifact("result.txt")
        copy = self.archive / "result.txt"
        self.assertEqual(Path(result.path), copy)
        self.assertEqual(result.sha256, hashlib.sha256(made.read_bytes()).hexdigest())
        made.write_bytes(b"changed")
        self.assertEqual(copy.stat().st_size, 2**20 + 1)
        if os.name == "posix":
            for path in (source, copy, self.workspace, self.archive):
                self.assertFalse(stat.S_IMODE(path.stat().st_mode) & 0o077)
        with self.assertRaises(ValueError):
            context.artifact("inputs/v1/a")
        with self.assertRaises(ValueError):
            context.artifact("../results/v1/artifacts/result.txt")
        context.active = False
        with self.assertRaises(ValueError):
            context.artifact("result.txt")

    def test_no_partial_or_overwritten_output(self):
        with self.assertRaises(RuntimeError), private_output(self.root, Path("item")) as stream:
            stream.write(b"partial")
            raise RuntimeError("interrupted")
        self.assertFalse(list(self.root.iterdir()))
        (self.root / "item").write_bytes(b"user")
        with self.assertRaises(FileExistsError), private_output(self.root, Path("item")) as stream:
            stream.write(b"replacement")
        self.assertEqual((self.root / "item").read_bytes(), b"user")

    @unittest.skipUnless(os.name == "posix", "POSIX links")
    def test_reject_redirected_inputs_outputs_documents_and_artifacts(self):
        self.workspace.mkdir(parents=True)
        (self.workspace / "inputs").symlink_to(self.outside)
        with self.assertRaises((OSError, ValueError)):
            self.context()
        (self.workspace / "inputs").unlink()
        context = self.context()
        (self.workspace / "link").symlink_to(self.outside)
        (self.root / "results").symlink_to(self.outside)
        (self.workspace / "report").write_bytes(b"content")
        with self.assertRaises((OSError, ValueError)):
            context.artifact("report")
        (self.root / "delegate_documents").symlink_to(self.outside)
        writer = WorkspaceWriter(WorkspaceConfig(root=str(self.root)))
        with self.assertRaises(WorkspaceWriteError):
            writer.write_document(self.request, "text")
        self.assertFalse(list(self.outside.iterdir()))
        source = self.outside / "file"
        source.write_bytes(b"private")
        (self.workspace / "hard").hardlink_to(source)
        (self.workspace / "soft").symlink_to(source)
        plain = FrozenAgentContext(self.request, self.workspace, revision="v2")
        for path in ("hard", "soft", "link/file"):
            with self.assertRaises((ValueError, OSError)):
                plain.artifact(path)

    def test_private_journal_and_corrupt_snapshot(self):
        path = self.root / "work.sqlite"
        journal = WorkJournal(path)
        try:
            self.assertIsNone(journal.error)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            with journal.db:
                journal.db.execute("INSERT INTO works VALUES ('bad', '{}')")
        finally:
            journal.close()
        bad = WorkJournal(path)
        self.assertIsNone(bad.db)
        self.assertTrue(bad.error)
        untouched = self.root / "existing.txt"
        untouched.write_bytes(b"keep")
        mode = untouched.stat().st_mode
        self.assertIsNone(WorkJournal(untouched).db)
        self.assertEqual(untouched.read_bytes(), b"keep")
        self.assertEqual(untouched.stat().st_mode, mode)
        if os.name == "posix":
            pointer = self.root / "redirect"
            pointer.symlink_to(self.outside / "unintended")
            self.assertIsNone(WorkJournal(pointer).db)
            self.assertFalse(list(self.outside.iterdir()))

    def test_workspace_permissions_and_error_redaction(self):
        for workspace in ("", "  ", self.root.anchor, str(Path.home())):
            with self.assertRaises(ValueError):
                GeneralAgentConfig(workspace=workspace)
        agent, backend = self.backend()
        self.assertEqual(agent.config.workspace, str(self.root))
        self.assertEqual(agent.config.sandbox, "read-only")
        self.assertFalse(agent.config.network_access)
        error = AppServerError({"data": {"status_code": 401}, "message": "private-token"})
        self.assertEqual(classify_fault(error).code, "AUTH_FAILED")
        self.assertNotIn("private-token", str(error))
        with self.assertLogs("harness.bridge.execution") as logs:
            backend.record_fault("job", RuntimeError("private-token"))
        self.assertNotIn("private-token", str(logs.output))

    def test_network_opt_in_and_codex_only_environment(self):
        self.assertFalse(GeneralAgentConfig().network_access)
        self.assertFalse(template()["codex"]["network_access"])
        defaults = Path(__file__).resolve().parents[1] / "config" / "defaults.json"
        self.assertFalse(json.loads(defaults.read_text())["codex"]["network_access"])
        data = {"workspace": str(self.root), "codex": {"network_access": True}}
        self.assertTrue(HarnessSetup(data, self.base / "config.json").general.network_access)
        keep = {"HOME": str(self.base), "PATH": "/usr/bin", "CODEX_HOME": "login",
                "OPENAI_API_KEY": "codex-only", "LC_ALL": "C", "https_proxy": "local"}
        private = {"GEMINI_API_KEY": "fake", "GOOGLE_API_KEY": "fake",
                   "DEEPSEEK_API_KEY": "fake", "AWS_SECRET_ACCESS_KEY": "fake",
                   "GOOGLE_APPLICATION_CREDENTIALS": "fake", "BASH_ENV": "fake"}
        with patch.dict(os.environ, {**keep, **private}, clear=True):
            self.assertEqual(codex_environment(), keep)
            self.assertEqual(os.environ["GEMINI_API_KEY"], "fake")

    async def test_gemini_rejects_credential_echo(self):
        def answer(request):
            return httpx.Response(200, json={"candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": '{"speech":"test-api-secret"}'}]},
            }]})

        model = GeminiBackend(api_key="test-api-secret", model="gemini-test",
                              transport=httpx.MockTransport(answer))
        with self.assertRaises(RuntimeError) as caught:
            await model.generate("test", [])
        self.assertNotIn("test-api-secret", str(caught.exception))

    async def test_codex_policy_and_result_archive_without_process(self):
        agent, backend = self.backend()
        for enabled in (False, True):
            agent.config = GeneralAgentConfig(workspace=self.root, network_access=enabled)
            with (patch("harness.agents.codex.AppServer", autospec=True) as app,
                  patch.object(agent, "_run_turn", return_value=AgentResult("completed", "ok")) as turn):
                client = app.return_value
                client.request.return_value = {"thread": {"id": "thread"}}
                await agent.run(AgentRequest("test", str(enabled), "write"), AsyncMock())
                params = client.request.await_args.args[1]
                self.assertEqual(params["approvalPolicy"], "never")
                self.assertIs(params["config"]["sandbox_workspace_write.network_access"], enabled)
                policy = turn.await_args.args[1]["sandboxPolicy"]
                self.assertIs(policy["networkAccess"], enabled)
                self.assertEqual(policy["writableRoots"], [str(self.root)])
                self.assertTrue(policy["excludeSlashTmp"])
                self.assertTrue(policy["excludeTmpdirEnvVar"])
            backend.close_session_history("test")
        self.assertEqual(len(list((self.root / "results").glob("*/result.json"))), 2)

    async def test_session_reuse_cannot_see_retired_results(self):
        agent, backend = self.backend()
        with patch.object(agent, "_execute", new_callable=AsyncMock,
                          return_value=AgentResult("completed", "ok")):
            for session in ("test", "other"):
                await agent.run(AgentRequest(session, "job", "task"), AsyncMock())
            backend.close_session_history("test")
            self.assertEqual(set(agent._outcomes), {("other", "job")})
            self.assertEqual(set(agent._history), {("other", "job")})
            await agent.run(self.request, AsyncMock())
        actor = SimpleNamespace(session_id="test", result={"private": True}, agent_events=[])
        with patch.object(backend, "_require_work", return_value=actor):
            backend._retired_history.add("old")
            for method in (backend.get_work_result, backend.get_work_events):
                with self.assertRaises(ValueError):
                    method("test", "old")
