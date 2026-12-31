"""Protocol regressions using synthetic annotations and in-memory predictions."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from omni_eval.benchmarks import ovobench as ovo
from omni_eval.benchmarks import streamingbench as sb
from omni_eval.benchmarks import windows


class StreamingTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_intervals(self):
        self.assertEqual(windows.interval(20, 99, "official"), (20, 99))
        self.assertEqual(windows.interval(20, 99, "recent16"), (83, 99))
        self.assertEqual(windows.interval(88, 99, "recent16"), (88, 99))
        with self.assertRaises(ValueError):
            windows.interval(17, 17, "official")
        with self.assertRaises(ValueError):
            windows.interval(0, 8, "typo")

    def test_ovo_window_uses_playable_duration(self):
        decord = MagicMock()
        reader = decord.VideoReader.return_value
        reader.get_frame_timestamp.side_effect = [
            [(3, 3.1), (9.9, 10)],
            [(3, 3.1), (40.15, 40.25)],
        ]
        path = self.root / "toy.mp4"
        with patch.dict("sys.modules", {"decord": decord}), patch.object(windows, "cut") as cut:
            self.assertEqual(windows.ovo_prefix(path, self.root, "recent16"), path)
            cut.assert_not_called()
            windows.ovo_prefix(path, self.root, "recent16")
            self.assertEqual(cut.call_args.args[2:], (21.25, 37.25))

    def test_native_streamingbench(self):
        data = self.root / "src" / "data"
        code = self.root / "src" / "benchmark"
        for folder in (data, code):
            folder.mkdir(parents=True)
        for name, template in (
            ("", "{} {} {} {} {}"),
            ("SQA", "{} {} {} {} {} {}"),
            ("Proactive", "{}"),
        ):
            suffix = "_PROACTIVE" if name == "Proactive" else ""
            (code / f"StreamingBench{name}.py").write_text(
                f"PROMPT_TEMPLATE{suffix} = {template!r}\nraise RuntimeError('Never execute!')\n"
            )
        question = {
            "question": "Which shape?",
            "time_stamp": "00:12450",
            "task_type": "Object Recognition",
            "answer": "D",
            "options": ["circle", "square", "rectangle", "triangle", "extra"],
        }
        record = {"video_path": "videos/sample_132_real.mp4", "questions": [question]}
        sqa = dict(
            record,
            questions=[
                dict(question, task_type="Sequential Question Answering", time_stamp="01:20")
            ],
        )
        for split, value in {
            "real": [record],
            "omni": [],
            "sqa": [[sqa, sqa], [sqa]],
            "proactive": [],
        }.items():
            (data / f"questions_{split}.json").write_text(json.dumps(value))
        samples = list(sb.samples(self.root, {}, "official"))
        self.assertEqual(len({s["id"] for s in samples}), 4)
        self.assertEqual(samples[0]["time"], 770)
        self.assertNotIn("extra", samples[0]["prompt"])
        self.assertNotIn("Answer: D", samples[1]["prompt"])
        self.assertIn("Answer: D", samples[2]["prompt"])
        self.assertNotIn("Answer: D", samples[3]["prompt"])

        model = MagicMock()
        model.generate_media.return_value = "The correct answer is (D)."
        with patch.object(sb, "_media"):
            for mode, start in (("official", 710), ("recent16", 754)):
                result = sb.predict(samples[0], model, self.root, {}, mode)
                self.assertEqual(result["interval"], [start, 770])
                self.assertTrue(result["correct"])
        self.assertTrue(model.generate_media.call_args.kwargs["merge_audio_from_same_content"])

    def test_proactive_poll_and_generation(self):
        sample = {
            "video": "toy.mp4",
            "task": "Proactive Output",
            "group": "contextual",
            "time": 8,
            "target_time": 27,
            "target": "mark",
            "prompt": "respond",
            "gate": "ask",
        }
        for window, start in (("official", 8), ("recent16", 9)):
            model = MagicMock()
            model.generate_media.side_effect = ["No"] * 16 + ["Yes", "mark!"]
            with patch.object(sb, "_media", side_effect=lambda *args: object()) as get_media:
                row = sb.predict(sample, model, self.root, {}, window)
            self.assertEqual(row["trigger"], 25)
            self.assertEqual(row["polls"][-1]["interval"], [start, 25])
            self.assertEqual(get_media.call_count, 17)
            calls = model.generate_media.call_args_list
            self.assertIs(calls[-1].args[0], calls[-2].args[0])
            self.assertEqual(calls[-1].args[1], "respond")
            self.assertTrue(row["correct"])
            self.assertFalse(sb._correct(dict(row, trigger=24)))
            self.assertFalse(sb._correct(dict(row, response="other")))

        model = MagicMock()
        model.generate_media.return_value = "No"
        with patch.object(sb, "_media"):
            missed = sb.predict(sample, model, self.root, {}, "recent16")
        self.assertIsNone(missed["trigger"])
        self.assertEqual(missed["polls"][-1]["interval"], [15, 31])
        self.assertFalse(missed["correct"])

    def test_question_average_includes_invalid_and_missed(self):
        choice = {"task": "Counting", "group": "real", "target": "B", "response": "b"}
        missed = {
            "task": "Proactive Output",
            "group": "contextual",
            "target": "X",
            "target_time": 12,
            "trigger": None,
            "response": "",
        }
        result = sb.score([choice, choice, dict(choice, response=""), missed], {}, "official")
        self.assertEqual(result["score"], 50)
        self.assertEqual(result["counts"]["Counting"], {"correct": 2, "total": 3})

    def test_all_ovo_groups(self):
        data = self.root / "data"
        data.mkdir()
        (self.root / "constant.py").write_text(
            "BR_PROMPT_TEMPLATE='{} {}'\nREC_PROMPT_TEMPLATE='{}'\n"
            "SSR_PROMPT_TEMPLATE='{}'\nCRR_PROMPT_TEMPLATE='{}'\n"
        )
        annotations = [
            {"task": "HLD", "id": 1, "question": "Color?", "options": ["blue", "green"], "gt": 0},
            {"task": "OCR", "id": 2, "question": "Text?", "options": ["A", "B"], "gt": 1},
            {"task": "CRR", "id": 3, "question": "Next?", "test_info": [{"type": 0}, {"type": 1}]},
            {"task": "SSR", "id": 4, "test_info": [{"type": 1, "step": "stir"}]},
            {"task": "REC", "id": 5, "activity": "jump", "test_info": [{"count": 12}]},
        ]
        (data / "ovo_bench_new.json").write_text(json.dumps(annotations))
        samples = list(ovo.samples(self.root, {}, "official"))
        self.assertEqual(Path(samples[2]["probes"][1]["video"]).name, "3_1.mp4")
        self.assertEqual(samples[0]["probes"][0]["prompt"], "Color? A. blue; B. green;")
        model = MagicMock()
        model.generate.side_effect = ["A", "A", "N", "yes", "Yes", "count 12"]
        rows = [ovo.predict(x, model, self.root, {}, "official") for x in samples]
        self.assertFalse(model.generate.call_args.kwargs["use_audio"])
        result = ovo.score(rows, {}, "official")
        self.assertEqual(result["probes"], 6)
        self.assertEqual(result["subtasks"]["CRR"], 50)
        self.assertAlmostEqual(result["groups"]["forward"], 250 / 3)
        self.assertAlmostEqual(result["score"], (100 + 0 + 250 / 3) / 3)
        model.generate.side_effect = [""]
        with self.assertRaises(RuntimeError):
            ovo.predict(samples[0], model, self.root, {}, "official")
