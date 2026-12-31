import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from omni_eval.benchmarks import judge, omnipro
from omni_eval.benchmarks import proactivevideoqa as pv


def example():
    return {
        "id": "WEB:q",
        "subset": "WEB",
        "video": "video.mp4",
        "duration": 7.5,
        "conversation": [{"time": 0, "content": "What?"}, {"time": 2, "content": "cue"}],
        "answer": [{"content": "a", "reply_timespan": [0, 6], "related_timespan": [0, 3]}],
    }


@patch.dict(sys.modules, {"torch": SimpleNamespace(inference_mode=nullcontext)})
class ChatTest(unittest.TestCase):
    def test_text_from_both_checkpoint_formats(self):
        engine = Mock()
        for answer in ("Yes.", "The player scores."):
            for result in ((answer, "prompt"), (answer, "prompt", None)):
                with self.subTest(result=result):
                    engine.model.chat.return_value = result
                    self.assertEqual(pv._chat(engine, ["frame", "audio"], "Q", True), answer)
                    kwargs = engine.model.chat.call_args.kwargs
                    self.assertTrue(kwargs["return_prompt"])
                    self.assertFalse(kwargs["generate_audio"])
                    self.assertEqual(
                        kwargs["msgs"], [{"role": "user", "content": ["frame", "audio", "Q"]}]
                    )

    def test_invalid_response_is_not_scored(self):
        engine = Mock()
        for result in ("No", (None, "prompt", None), ("Yes",)):
            with self.subTest(result=result), self.assertRaises(TypeError):
                engine.model.chat.return_value = result
                pv._chat(engine, ["frame"], "Q", False)


class Windows(unittest.TestCase):
    def test_schedule(self):
        sample = example()
        self.assertEqual(list(pv._windows(sample)), [(0, 2, 2), (2, 4, 2), (4, 6, 2), (6, 7.5, 2)])
        for subset in ("EGO", "TV", "VAD"):
            sample["subset"] = subset
            self.assertEqual(list(pv._windows(sample)), [(0, 5, 1), (5, 7.5, 1)])
        sample["duration"] = 30
        self.assertEqual(list(pv._windows(sample)), [(0, 5, 1), (5, 10, 1)])

    def test_two_frames_per_audio_segment(self):
        video = pv._Video.__new__(pv._Video)
        video.pts = np.arange(12) / 4
        video.audio = np.arange(32000, dtype="float32")
        video.reader = Mock()
        video.reader.get_batch.return_value.asnumpy.return_value = np.zeros(
            (4, 8, 8, 3), dtype="uint8"
        )
        media, times = video.inputs(0, 2, 2)
        self.assertEqual(times, [0, 0.5, 1, 1.5])
        self.assertEqual(len(media), 6)
        self.assertEqual(media[0].size, (448, 448))
        np.testing.assert_array_equal(np.concatenate([media[2], media[5]]), video.audio)
        self.assertEqual(pv._indices(np.array([0.0, 1.1, 1.9, 2.0]), 1, 2, 2), [1, 2])

    @patch.object(pv, "_chat", side_effect=["Yes.", "a", "no", "no", "no"])
    @patch.object(pv, "_Video")
    def test_gate_reuses_window(self, video, chat):
        video.return_value.inputs.side_effect = [([object()], [t]) for t in (0, 2, 4, 6)]
        config = SimpleNamespace(audio_chunk_length=1)
        engine = SimpleNamespace(model=SimpleNamespace(config=config))
        output = pv.predict(example(), engine, Path("."), {}, "official")
        self.assertEqual([w["response"] for w in output["windows"]], ["a", None, None, None])
        self.assertEqual([w["time"] for w in output["windows"]], [2, 4, 6, 7.5])
        self.assertEqual(chat.call_count, 5)
        self.assertIs(chat.call_args_list[0].args[1], chat.call_args_list[1].args[1])
        self.assertEqual(chat.call_args_list[1].args[2], "cue\n\nWhat?")
        self.assertNotIn("cue", chat.call_args_list[2].args[2])

    def test_pauc(self):
        turn = example()["answer"][0]
        self.assertEqual(pv._pauc(turn, []), 0.25)
        self.assertEqual(pv._pauc(turn, [(6, 3)]), 0.625)
        self.assertAlmostEqual(pv._pauc(turn, [(2, 3), (5, 1)]), 0.875)
        self.assertAlmostEqual(pv._pauc(turn, [(0, 1), (3, 2)]), 0.375)

    def test_export_no_network(self):
        row = {**example(), "question": "What?", "windows": [{"time": 2, "response": "a"}]}
        with tempfile.TemporaryDirectory() as folder:
            predictions = Path(folder) / "predictions.jsonl"
            output = Path(folder) / "requests.jsonl"
            source = Path(folder) / "rubric.py"
            source.write_text(
                "raise RuntimeError('Must not execute this file')\n"
                "def create_openai_batch_input():\n    instruction = 'example'\n"
            )
            predictions.write_text(json.dumps(row) + "\n")
            args = [
                "judge",
                "--predictions",
                str(predictions),
                "--official-script",
                str(source),
                "--export",
                str(output),
            ]
            with patch.object(sys, "argv", args):
                judge.main()
            request = json.loads(output.read_text())
            self.assertEqual(request["messages"][0], {"role": "system", "content": "example"})
            with self.assertRaisesRegex(ValueError, "Missing judgment"):
                pv.score([row], {"judgments": Path(folder) / "missing.jsonl"}, "official")

    def test_moonshot_sdk_and_ratings_resume(self):
        import httpx

        row = {**example(), "question": "What?", "windows": [{"time": 2, "response": "a"}]}
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        predictions, rubric, ratings = (root / f for f in ("preds.jsonl", "rubric.py", "ratings.jsonl"))
        predictions.write_text(json.dumps(row) + "\n")
        rubric.write_text("def create_openai_batch_input():\n    instruction = 'the rubric'\n")
        args = ["judge", "--predictions", str(predictions), "--official-script", str(rubric),
                "--output", str(ratings)]
        self.enterContext(patch.object(sys, "argv", args))
        self.enterContext(patch.dict(os.environ, {
            "MOONSHOT_API_KEY": "moonshot-fixture", "OPENAI_API_KEY": "unrelated",
            "OPENAI_BASE_URL": "https://unused.invalid/v1",
        }, clear=True))

        def answer(transport, request):
            self.assertEqual(str(request.url), "https://api.moonshot.cn/v1/chat/completions")
            self.assertEqual(request.headers["authorization"], "Bearer moonshot-fixture")
            self.assertEqual(json.loads(request.content), {
                "model": "kimi-k3", "temperature": 1.0,
                "messages": [{"role": "system", "content": "the rubric"}, {
                    "role": "user", "content": "Question: What?\nGround Truth Answer: a\nPredicted Answer: a"
                }],
            })
            return httpx.Response(200, request=request, json={
                "id": "result", "object": "chat.completion", "created": 1, "model": "kimi-k3",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "3", "reasoning_content": "1"}}],
            })

        with patch.object(httpx.HTTPTransport, "handle_request", autospec=True, side_effect=answer) as send:
            judge.main()
            judge.main()
            self.assertEqual(send.call_count, 1)
            settings = json.loads(ratings.read_text())
            self.assertNotIn("moonshot-fixture", ratings.read_text())
            self.assertEqual(settings["temperature"], 1.0)
            self.assertEqual(settings["judge"], "kimi-k3")
            self.assertEqual(pv.score([row], {"judgments": ratings}, "official")["score"], 87.5)
            for change in ({"temperature": 0}, {"endpoint": "other"}, {"judge": "other"}):
                with self.subTest(change=change):
                    ratings.write_text(json.dumps({**settings, **change}) + "\n")
                    with self.assertRaisesRegex(ValueError, "Grading settings"):
                        judge.main()
                    with self.assertRaisesRegex(ValueError, "Grading settings"):
                        pv.score([row], {"judgments": ratings}, "official")
            self.assertEqual(send.call_count, 1)

    def test_judgment_integrity(self):
        row = {
            **example(),
            "question": "What?",
            "windows": [
                {"time": t, "response": r}
                for t, r in [(1, None), (2, "a"), (4, "a"), (6, "b"), (8, "c")]
            ],
        }
        _, jobs = next(judge.turns(row))
        self.assertEqual([job["time"] for job in jobs], [2, 6])
        self.assertTrue(jobs[-1]["prompt"].endswith("Predicted Answer: a b"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ratings.jsonl"
            config = {"judgments": path}
            path.write_text("".join(json.dumps({"id": j["id"], "rating": 3}) + "\n" for j in jobs))
            self.assertAlmostEqual(pv.score([row], config, "official")["score"], 87.5)
            row["windows"][1]["response"] = "different"
            with self.assertRaisesRegex(ValueError, "Missing judgment"):
                pv.score([row], config, "official")


class Probe(unittest.TestCase):
    def test_schedule_and_replay(self):
        item = {
            "id": "case",
            "task": "snapshot_counting",
            "ground_truth": [{"trigger_time_sec": 9}],
            "duration": 13,
        }
        plan = omnipro._plan(item, 42, None)
        self.assertEqual(plan, omnipro._plan(item, 42, None))
        self.assertEqual(plan["probes"][1]["time_sec"], 10)
        self.assertEqual(
            omnipro._plan(item, 42, {"0": {"pre": 4, "post": 11}})["probes"][1]["time_sec"], 11
        )
        with self.assertRaises(KeyError):
            omnipro._plan(item, 42, {"0": {"pre": 4}})
        item["task"] = "sequential_step_instruction"
        self.assertEqual(
            omnipro._plan(item, 42, None)["probes"],
            [{"gt_idx": 0, "probe_type": "post", "time_sec": 11}],
        )

    def test_pair_and_post_only(self):
        pair = {
            "task": "snapshot_counting",
            "ground_truth": [{"count": 2}],
            "predictions": [
                {"probe_type": "pre", "gt_idx": 0, "parsed": {"triggered": False}},
                {"probe_type": "post", "gt_idx": 0, "parsed": {"triggered": True, "count": 1}},
            ],
        }
        mcq = {
            "task": "event_narration",
            "ground_truth": [{}],
            "order": [0],
            "predictions": [
                {"probe_type": "post", "gt_idx": 0, "parsed": {"choice": "A"}},
            ],
        }
        self.assertEqual(omnipro.score([pair, pair, mcq], {}, "official")["score"], 50)
        pair["predictions"][1]["parsed"]["count"] = 2
        self.assertEqual(omnipro.score([pair], {}, "official")["score"], 100)
        pair["predictions"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            omnipro.score([pair], {}, "official")


if __name__ == "__main__":
    unittest.main()
