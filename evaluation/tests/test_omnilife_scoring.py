"""Exercise the bundled Omni-Life scorer and local judge cache without a service."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError


OMNI = Path(__file__).resolve().parents[1] / "omni"
CODE = OMNI / "online/runners/omni-life/dependencies"
with patch.dict(sys.modules), patch.object(sys, "path", [str(CODE / "duplex_eval"), str(OMNI), *sys.path]):
    import omnilife_data_score as scoring
    import run_queue


class OmniLifeScoringTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.args = SimpleNamespace(out=self.root / "scores", judge_cache=self.root / "cache",
                                    max_new_requests=2, offline=True,
                                    code=CODE, dataset=self.root,
                                    predictions=self.root / "predictions.jsonl")

    def test_media_tail_uses_bundled_adapter(self):
        with patch.object(sys, "path", [str(CODE), *sys.path]):
            from duplex_eval import omnilife_native_worker
            tail = omnilife_native_worker.load_team_tail(CODE)
        self.assertTrue(callable(tail.terminal_av_packets))

    def test_streaming_scores_keep_acknowledgements_and_pending_bounds(self):
        silent = dict(annotation_end_s=4, media_end_s=4, required_events=[],
                      optional_progress=[], task_zh="注意门的动静。")
        event = dict(event_id="door", observable_onset_s=1, response_windows_s=[[1, 3]],
                     facts=[dict(id="opened", observable_onset_s=1, reference_zh="门开了")])
        cases = {"quiet": silent, "ack": silent, "door": dict(silent, required_events=[event])}
        replies = {"quiet": [], "ack": [dict(phase="video", video_s=1, text="好的。")],
                   "door": [dict(phase="video", video_s=2, text="门开了。")]}
        rows = [dict(case_id=key, capture_protocol=scoring.PROTOCOL, capture_complete=True,
                     eof_opportunity=True, replies=items) for key, items in replies.items()]
        run_queue.write_jsonl(self.args.predictions, rows)
        scoring.write_json(self.root / "protocol/semantic-judge.json", {"rules_zh": ["fixture"]})
        with patch.object(scoring, "load_cases", return_value=cases), patch.object(scoring, "require_hash"), \
                patch.dict(sys.modules), patch.object(sys, "path", sys.path.copy()):
            scoring.score_run(self.args)
        report = scoring.read_json(self.args.out / "streaming_summary.json")
        scenes = scoring.read_json(self.args.out / "per_scene.json")
        self.assertTrue(scenes["quiet"]["full_correct"])
        self.assertEqual(scenes["ack"]["extra_response_indices"], [0])
        self.assertFalse(scenes["ack"]["full_correct"])
        self.assertEqual(scenes["door"]["status"], "pending_semantics")
        self.assertFalse(report["semantic_review_complete"])
        tracks = {name for name, values in report.items() if isinstance(values, dict) and "all" in values}
        self.assertEqual(tracks, {"main"})
        self.assertEqual(report["main"]["silence"]["correct_min"], 1)
        self.assertEqual(report["main"]["all"]["correct_min"], 1)
        self.assertEqual(report["main"]["all"]["correct_max"], 2)
        self.assertEqual(report["event_diagnostics"]["replies"], 2)
        self.assertEqual(report["judge_receipt_schema"], run_queue.JUDGE_SCHEMA)
        self.assertEqual((report["judge_requested"], report["judge_temperature"]), ("kimi-k3", 1.0))

    def test_rate_limit_retry_and_offline_receipt_validation(self):
        endpoint = "https://api.moonshot.cn/v1/chat/completions"
        payload = scoring.judge_payload([{"role": "user", "content": "fixture"}])
        key = scoring.request_key(payload)
        jobs = {key: dict(payload=payload, maximum=1)}
        self.args.offline = False
        response = dict(model="kimi-k3", id="result", choices=[
            dict(finish_reason="stop", message={"content": "1"})])
        with patch.dict(os.environ, MOONSHOT_API_KEY="fixture"), \
                patch.object(scoring, "build_opener") as opener, patch.object(scoring.time, "sleep") as sleep:
            transport = opener.return_value.open
            transport.side_effect = [HTTPError(endpoint, 429, "busy", {"Retry-After": "19"}, io.BytesIO()),
                                     io.BytesIO(json.dumps(response).encode())]
            receipt = scoring.judge_jobs(self.args, jobs)[key]
        self.assertIsInstance(opener.call_args.args[0], scoring.RejectRedirects)
        self.assertEqual(transport.call_count, 2)
        sleep.assert_any_call(19)
        for call in transport.call_args_list:
            request = call.args[0]
            self.assertEqual(request.full_url, endpoint)
            self.assertEqual(request.get_header("Authorization"), "Bearer fixture")
            self.assertEqual(json.loads(request.data), dict(messages=payload["messages"],
                             model="kimi-k3", temperature=1.0, max_completion_tokens=4096))
        self.assertEqual(receipt["decision"], 1)
        self.args.offline = True
        with patch.object(scoring, "build_opener", side_effect=AssertionError("offline request")):
            self.assertEqual(scoring.judge_jobs(self.args, jobs)[key], receipt)
            for field, value in dict(schema="old", endpoint="other", temperature=0, model="other",
                                     request_key="other", finish_reason="length", decision=0).items():
                with self.subTest(field=field):
                    scoring.write_json(self.args.judge_cache / (key + ".json"), {**receipt, field: value})
                    with self.assertRaisesRegex(ValueError, "Invalid cached"):
                        scoring.judge_jobs(self.args, jobs)

    def test_queue_rejects_stale_or_incomplete_summaries(self):
        summary = dict(judge_requested=scoring.MODEL, judge_receipt_schema=scoring.JUDGE_SCHEMA,
                       judge_temperature=scoring.TEMPERATURE, judge_endpoint=scoring.ENDPOINT,
                       capture_protocol=scoring.PROTOCOL, predictions_sha256="current",
                       captured_cases=400, semantic_review_complete=True, main={"all": {"determined": 400}})
        status = run_queue.scoring_status
        self.assertEqual(status(summary, scoring.PROTOCOL, "current"), "scored")
        smoke = {**summary, "scope": "smoke", "captured_cases": 2, "main": {"all": {"determined": 2}}}
        self.assertEqual(status(smoke, scoring.PROTOCOL, "current", smoke=True), "scored")
        self.assertIsNone(status(smoke, scoring.PROTOCOL, "current"))
        self.assertIsNone(status(summary, scoring.PROTOCOL, "current", smoke=True))
        for field, value in dict(judge_requested="old", judge_receipt_schema="old",
                                 judge_temperature=0, judge_endpoint="other",
                                 capture_protocol="old", predictions_sha256="old", captured_cases=399,
                                 semantic_review_complete=False).items():
            with self.subTest(field=field):
                self.assertIsNone(status({**summary, field: value}, scoring.PROTOCOL, "current"))

    def test_queue_reruns_old_report_using_environment_only(self):
        self.args.predictions.write_text("")
        report = self.root / "scores_kimi_k3/streaming_summary.json"
        scoring.write_json(report, {"judge_requested": "old"})
        with patch.object(run_queue.subprocess, "Popen") as popen:
            with patch.dict(os.environ, MOONSHOT_API_KEY=" "), self.assertRaisesRegex(RuntimeError, "MOONSHOT_API_KEY"):
                run_queue.score_run(self.root, self.args.predictions, print, protocol=scoring.PROTOCOL)
            popen.assert_not_called()
            popen.return_value.wait.return_value = 1
            with patch.dict(os.environ, MOONSHOT_API_KEY="fixture"):
                status = run_queue.score_run(self.root, self.args.predictions, lambda *a, **kw: None,
                                             protocol=scoring.PROTOCOL)
            self.assertEqual(status, "score_failed")
            self.assertEqual(popen.call_args.kwargs["env"]["MOONSHOT_API_KEY"], "fixture")
            command = popen.call_args.args[0]
            self.assertNotIn("fixture", command)
            self.assertNotIn("--offline", command)
