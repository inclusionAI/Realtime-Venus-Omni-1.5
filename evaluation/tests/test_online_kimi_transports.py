"""Exercise OmniInteract and ViSpeak requests and cache replay without a network."""
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


OMNI = Path(__file__).resolve().parents[1] / "omni"
RUNNERS = OMNI / "online/runners"
NATIVE = RUNNERS / "omniinteract/dependencies/native_audio_v2"
VISPEAK = RUNNERS / "vispeak"
ENDPOINT = "https://api.moonshot.cn/v1/chat/completions"
KEY = "test-private-key"


def completion(content):
    return dict(model="kimi-k3", id="result", choices=[
        dict(finish_reason="stop", message=dict(content=json.dumps(content)))])


class KimiTransportTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, MOONSHOT_API_KEY=KEY))
        self.enterContext(patch.dict(sys.modules))
        self.enterContext(patch.object(sys, "path", [str(OMNI), *sys.path]))
        for name in ("common", "protocol", "kimi_judge", "venus_kimi", "judge_protocol", "api_next"):
            sys.modules.pop(name, None)

    def check_body(self, body, messages):
        self.assertEqual(body, dict(model="kimi-k3", temperature=1.0, max_completion_tokens=4096,
                                    stream=False, messages=messages))
        self.assertNotIn(KEY, json.dumps(body))

    def test_omniinteract_replays_only_matching_verdicts(self):
        sys.path.insert(0, str(NATIVE))
        k = runpy.run_path(str(NATIVE / "run_eval.py"))["k"]
        httpx = Mock()
        post = httpx.Client.return_value.post
        post.return_value.status_code = 200
        post.return_value.json.return_value = completion(dict(flag="Neutral", score=1, rationale="okay"))
        system, question = k.EARLY_SYSTEM_PROMPT, "test"
        with patch.object(k, "httpx", httpx), k.HttpxKimiTransport(1, 0) as transport:
            live = k.KimiScorer(transport, self.root)
            content = live._generate(system, question)
        self.assertFalse(httpx.Client.call_args.kwargs["follow_redirects"])
        self.assertFalse(httpx.Client.call_args.kwargs["trust_env"])
        self.assertEqual(post.call_args.args, (ENDPOINT,))
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer " + KEY)
        body = post.call_args.kwargs["json"]
        self.check_body(body, [dict(role=role, content=[dict(type="text", text=text)])
                               for role, text in (("system", system), ("user", question))])
        key = k.request_hash(body)
        self.assertNotEqual(key, k.request_hash(dict(body, temperature=0)))
        path = self.root / f"{key}.json"
        self.assertNotIn(KEY, path.read_text())
        receipt = json.loads(path.read_bytes())
        self.assertEqual(receipt["settings"]["endpoint"], ENDPOINT)
        self.assertEqual(receipt["settings"]["temperature"], 1.0)
        os.environ.pop("MOONSHOT_API_KEY")
        offline = k.KimiScorer(k.Offline(), self.root)
        self.assertEqual(offline._generate(system, question), content)
        for change in (dict(settings={}), dict(model="old"), dict(request_sha256="other"),
                       dict(settings=dict(receipt["settings"], temperature=0)),
                       dict(settings=dict(receipt["settings"], endpoint="other"))):
            with self.subTest(change=change):
                path.write_text(json.dumps(dict(receipt, **change)))
                with self.assertRaisesRegex(ValueError, "Invalid cached"):
                    offline._generate(system, question)

    def test_vispeak_transport_and_receipt_replay(self):
        # Only OneStreamer's scoring/data modules are external.
        native = VISPEAK / "dependencies/native_scoring"
        sys.path[:0] = [str(VISPEAK / "code"), str(native)]
        task = "Gesture_Understanding"
        scorer = SimpleNamespace(response_is_in_time=Mock(), build_prompt=Mock(),
                                 parse_json_response=json.loads, score_payload=lambda kind, p: sum(p.values()))
        sys.modules.update({
            "vispeak.prompts": SimpleNamespace(ACTIVE_TASKS=[task]),
            "vispeak.scoring": scorer,
            "common": SimpleNamespace(atomic=lambda path, value: path.write_text(json.dumps(value))),
            "score": SimpleNamespace(__file__=__file__),
        })
        import api_next as api
        import judge_protocol
        api.VIS = self.root
        (self.root / "responses").mkdir()
        (self.root / "data/annotations").mkdir(parents=True)
        (self.root / f"data/annotations/{task}.json").write_text(json.dumps([{}] * 800))
        (self.root / "src/vispeak").mkdir(parents=True)
        (self.root / "src/vispeak/scoring.py").touch()

        def load():
            return runpy.run_path(str(native / "backfill2.py"), dict(work=self.root, throttle=Mock()))

        messages = [dict(role="user", content="hello")]
        key = api.fingerprint(messages)
        response = completion(dict(gesture=3, context=2))
        with patch.object(api, "build_opener") as opener:
            send = opener.return_value.open
            send.return_value = io.BytesIO(json.dumps(response).encode())
            result = load()["ask"](key, "gu", messages)
            self.assertIsNotNone(result)
            send.assert_called_once()
            self.assertIn(api.kimi.RejectRedirects, opener.call_args.args)
            request, = send.call_args.args
            self.assertEqual(request.full_url, ENDPOINT)
            self.assertEqual(request.get_header("Authorization"), "Bearer " + KEY)
            self.check_body(json.loads(request.data), messages)
            send.return_value = io.BytesIO(json.dumps(dict(response, model="other")).encode())
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                api.fetch(messages)
        os.environ.pop("MOONSHOT_API_KEY")
        path = self.root / "responses" / f"{key}.json"
        self.assertNotIn(KEY, path.read_text())
        self.assertEqual(load()["receipts"][key], result)
        for change in (dict(api="other"), dict(model="other"), dict(temperature=0)):
            with self.subTest(change=change):
                settings = dict(result["settings"], **change)
                with self.assertRaises(ValueError):
                    judge_protocol.check_settings(settings)
                path.write_text(json.dumps(dict(result, settings=settings)))
                self.assertNotIn(key, load()["receipts"])
        with self.assertRaisesRegex(RuntimeError, "MOONSHOT_API_KEY"):
            load()["ask"](key, "gu", messages)
