"""Exercise InteractionBench's pinned judge adapter without a model or network."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
import urllib.request


OMNI = Path(__file__).resolve().parents[1] / "omni"
BENCH = OMNI / "online/runners/interactionbench"
MEMORY = OMNI / "online/memory/interactionbench"


class APIJudge:
    """Constructor contract of the upstream judge used by the pinned evaluator."""

    def __init__(self, model, base_url, api_key_env, cache_path, prompt_version, max_tokens, max_retries):
        self.name = f"api:{model}"
        self.base_url, self.api_key_env, self.cache_path = base_url, api_key_env, cache_path
        self.prompt_version, self.max_tokens, self.max_retries = prompt_version, max_tokens, max_retries
        self.timeout_s = 120


def response(content, finish):
    body = dict(choices=[dict(message={"content": content, "reasoning_content": "0"}, finish_reason=finish)])
    return io.BytesIO(json.dumps(body).encode())


class InteractionKimiTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(sys.modules))
        self.enterContext(patch.object(sys, 'dont_write_bytecode', True))
        self.enterContext(patch.object(sys, "path", [str(OMNI), *sys.path]))
        self.enterContext(patch.dict(os.environ, MOONSHOT_API_KEY="fixture"))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.official = runpy.run_path(str(BENCH / "dependencies/runner/scoring/score_ready.py"))
        self.api = SimpleNamespace(APIJudge=APIJudge)
        self.base = SimpleNamespace(_SCORE_RE=re.compile("[01]"), parse_score=int)
        self.opener = self.enterContext(patch.object(urllib.request, "build_opener"))
        self.transport = self.opener.return_value.open

    def test_missing_key_stops_before_constructing_judge(self):
        with patch.dict(os.environ, MOONSHOT_API_KEY=" ", OPENAI_API_KEY="unused"):
            with self.assertRaisesRegex(RuntimeError, "MOONSHOT_API_KEY"):
                self.official["make_judge"](self.api, self.base, self.root)
        self.opener.assert_not_called()

    def test_official_request_and_truncation_retry(self):
        self.transport.side_effect = [response("", "length"), response("1", "stop")]
        judge = self.official["make_judge"](self.api, self.base, self.root)
        self.assertEqual(judge._generate("unchanged"), "1")
        self.assertEqual(judge.api_key_env, "MOONSHOT_API_KEY")
        self.assertEqual(judge.base_url, "https://api.moonshot.cn/v1")
        self.assertIsInstance(self.opener.call_args.args[0], self.official["venus_kimi"].RejectRedirects)
        self.assertEqual(self.transport.call_count, 2)
        for budget, call in zip((4096, 8192), self.transport.call_args_list):
            request = call.args[0]
            self.assertEqual(request.full_url, "https://api.moonshot.cn/v1/chat/completions")
            self.assertEqual(request.get_header("Authorization"), "Bearer fixture")
            self.assertEqual(json.loads(request.data), dict(
                model="kimi-k3", temperature=1.0, max_completion_tokens=budget,
                messages=[dict(role="user", content="unchanged")]))
        ledger = next(self.root.glob("*retry_ledger.jsonl")).read_text()
        self.assertNotIn("fixture", ledger)
        self.assertEqual([json.loads(line)["temperature"] for line in ledger.splitlines()], [1.0, 1.0])

    def test_smoke_uses_new_cache_and_preserves_v2_prompt_in_both_profiles(self):
        score = runpy.run_path(str(BENCH / "code/interaction_smoke.py"))["score_smoke"]
        sys.modules["venus_merged"] = SimpleNamespace(merged_manifest=lambda model: {"checkpoint_sha256": "model"})
        write = self.official["atomic"]
        catalog = self.root / "catalog.json"
        write(catalog, {})

        def evaluate(cfg, judge):
            self.assertFalse(Path(cfg.judge_cache).exists())
            self.assertEqual((cfg.judge, cfg.judge_prompt, judge.prompt_version), ("api:kimi-k3", "v2", "v2"))
            return {"overall": {"total_score": int(judge._generate("prompt"))}}, [{"item_id": "one"}]

        evaluation = SimpleNamespace(EvalConfig=SimpleNamespace, evaluate=evaluate, write_outputs=Mock())
        self.official["sources"] = lambda: ({}, {"one": {}}, evaluation, self.base, self.api)
        for memory in (True, False):
            root = self.root / str(memory)
            write(root / "smoke_scoring/kimi_k3_v2_cache.jsonl", {})
            write(root / "RUN_CONFIG.json", dict(checkpoint_sha256="model", role="profile", fps=2, chunk_ms=500,
                  input_catalog_sha256=self.official["sha"](catalog), window_s=12 if memory else 8))
            self.transport.return_value = response("1", "stop")
            with patch.dict(score.__globals__, verify_predictions=lambda *a, **kw: [{"item_id": "one"}]):
                score(self.official, root, root, catalog, "model", "profile", memory=memory)
            self.assertEqual(self.official["read"](root / "SMOKE_SCORE.json")["overall"]["total_score"], 1)
        self.assertEqual(self.transport.call_count, 2)

    def run_memory(self):
        entry = runpy.run_path
        script = str(MEMORY / "code/score_live.py")
        with patch.object(sys, "argv", [script, str(self.root)]), patch.object(os, "umask"), \
                patch.object(runpy, "run_path", return_value=self.official):
            entry(script)

    def test_memory_partial_writes_scores_before_failing_the_job(self):
        write = self.official["atomic"]
        write(self.root / "shard_00/one.json", dict(item_id="one", complete=True))
        write(self.root / "INFERENCE_PARTIAL.json", dict(items=1, skipped=["two"]))
        write(self.root / "SCORE_COMPLETE.json", {"old": True})
        evaluation = SimpleNamespace(
            EvalConfig=SimpleNamespace, evaluate=lambda cfg, judge: ({}, [{"item_id": "one"}]),
            aggregate=lambda rows: {"overall": {"n_items": len(rows)}}, write_outputs=Mock())
        self.official["sources"] = lambda: ({}, {"one": {}, "two": {}}, evaluation, self.base, self.api)
        with patch("time.sleep", side_effect=AssertionError("unexpected retry")), self.assertRaises(SystemExit) as exc:
            self.run_memory()
        self.assertEqual(exc.exception.code, 1)
        evaluation.write_outputs.assert_called_once_with(
            self.root / "scores", {"overall": {"n_items": 1}}, [{"item_id": "one"}])
        self.assertEqual(self.official["read"](self.root / "SCORE_PARTIAL.json"), {"n_items": 1})
        self.assertFalse((self.root / "SCORE_COMPLETE.json").exists())

    def test_memory_all_items_skipped_has_no_aggregate(self):
        self.official["atomic"](self.root / "INFERENCE_PARTIAL.json", dict(items=0, skipped=["one"]))
        evaluation = Mock()
        self.official["sources"] = lambda: ({}, {"one": {}}, evaluation, self.base, self.api)
        with self.assertRaises(SystemExit) as exc:
            self.run_memory()
        self.assertTrue(exc.exception.code)
        evaluation.aggregate.assert_not_called()
        self.assertEqual(self.official["read"](self.root / "SCORE_PARTIAL.json"), {"n_items": 0})
        self.assertFalse((self.root / "SCORE_COMPLETE.json").exists())

    def test_memory_stops_on_rejected_request_without_logging_response(self):
        self.official["atomic"](self.root / "shard_00/one.json", dict(item_id="one", complete=True))
        evaluation = SimpleNamespace(EvalConfig=SimpleNamespace, evaluate=lambda cfg, judge: judge._generate("prompt"))
        self.official["sources"] = lambda: ({}, {"one": {}}, evaluation, self.base, self.api)
        for status in (400, 401, 403):
            self.transport.side_effect = HTTPError("https://example.invalid", status, "private",
                                                   {"X-Info": "private"}, io.BytesIO(b"private"))
            with patch("time.sleep", side_effect=AssertionError("unexpected retry")), \
                    self.assertRaisesRegex(self.official["JudgeRequestRejected"], f"HTTP {status}") as error:
                self.run_memory()
            self.assertNotIn("private", str(error.exception))
        self.assertEqual(self.transport.call_count, 3)

    def test_memory_rescores_despite_legacy_cache_verdict_and_completion_marker(self):
        write = self.official["atomic"]
        work = self.root / "partial_reports/live_follow_kimi"
        write(work / "verdicts/0.json", dict(item_id="one", score=0))
        write(work / "kimi_k3_v2_cache.jsonl", {})
        write(self.root / "shard_00/one.json", dict(item_id="one", complete=True))
        write(self.root / "INFERENCE_COMPLETE.json", dict(items=1))
        write(self.root / "SCORE_COMPLETE.json", {"old": True})

        def evaluate(cfg, judge):
            self.assertEqual((cfg.judge, cfg.judge_prompt), ("api:kimi-k3", "v2"))
            self.assertFalse(Path(cfg.judge_cache).exists())
            return {}, [dict(item_id="one", score=int(judge._generate("prompt")))]

        evaluation = SimpleNamespace(EvalConfig=SimpleNamespace, evaluate=evaluate, write_outputs=Mock(),
                                     aggregate=lambda rows: {"overall": {"total_score": rows[0]["score"]}})
        self.official["sources"] = lambda: ({}, {"one": {}}, evaluation, self.base, self.api)
        self.transport.return_value = response("1", "stop")
        with patch("time.sleep", side_effect=AssertionError("unexpected retry")):
            self.run_memory()
        self.transport.assert_called_once()
        self.assertEqual(self.official["read"](self.root / "SCORE_COMPLETE.json"), {"total_score": 1})
