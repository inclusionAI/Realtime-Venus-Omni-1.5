"""Synthetic fixtures exercise each offline protocol without loading a checkpoint."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from omni_eval.benchmarks import (
    daily_omni,
    lvomnibench,
    mcq,
    omnivideobench,
    worldsense,
)


class OfflineTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = Mock()

    def dump(self, rows, filename="data.json"):
        (self.root / filename).write_text(json.dumps(rows), encoding="utf-8")

    def test_daily(self):
        self.dump(
            [
                {
                    "Question": "Which note?",
                    "Choice": ["A. Do", "B. Re", "C. Mi", "D. Fa"],
                    "Answer": "C",
                    "video_id": "clip",
                    "Type": "Reasoning",
                    "video_category": "Music",
                    "video_duration": "30s",
                }
            ],
            "qa.json",
        )
        (item,) = daily_omni.samples(self.root, {}, "official")
        self.assertEqual(Path(item["audio"]), self.root / "Videos/clip/clip_audio.wav")
        self.assertIn("Which note?\nOptions:\nA. Do\nB. Re", item["prompt"])
        with patch.object(mcq, "_sidecar_media") as loader:
            self.model.generate_media.return_value = "C<|tts_eos|>"
            row = daily_omni.predict(item, self.model, self.root, {}, "official")
            loader.assert_called_once_with(item, 128)
        settings = self.model.generate_media.call_args.kwargs
        self.assertEqual(settings["num_beams"], 3)
        self.assertNotIn("system_prompt", settings)
        self.assertTrue(settings["use_tts_template"])
        self.assertTrue(settings["merge_audio_from_same_content"])
        self.assertEqual(row["prediction"], "C")
        self.assertEqual(daily_omni.score([row], {}, "official")["subtasks"]["duration/30.0"], 100)

    def test_worldsense_three_options(self):
        with (self.root / "WorldSense.tsv").open("w", newline="", encoding="utf-8") as f:
            table = csv.writer(f, delimiter="\t")
            table.writerow(
                [
                    "index",
                    "video",
                    "question",
                    "candidates",
                    "answer",
                    "domain",
                    "task_type",
                    "task_domain",
                    "duration",
                ]
            )
            table.writerow(
                [
                    7,
                    "clip",
                    "Which?",
                    "['A. X', 'B. Y', 'C. Z']",
                    "B",
                    "Games",
                    "Location",
                    "Understanding",
                    "<1min",
                ]
            )
        (item,) = worldsense.samples(self.root, {}, "official")
        self.assertEqual(item["id"], "7")
        self.assertNotIn("D.", item["prompt"])
        self.assertEqual(Path(item["audio"]), self.root / "audios/clip.wav")
        with patch.object(mcq, "_sidecar_media") as loader:
            self.model.generate_media.return_value = "b"
            row = worldsense.predict(item, self.model, self.root, {}, "official")
            loader.assert_called_once_with(item, 64)
            self.assertEqual(self.model.generate_media.call_args.kwargs["num_beams"], 1)
            self.assertNotIn("system_prompt", self.model.generate_media.call_args.kwargs)
            self.model.generate_media.side_effect = RuntimeError(
                "The expanded size of the tensor (8) must match the existing size (7) "
                "at non-singleton dimension 0.  Target sizes: [8, 16].  Tensor sizes: [7, 16]"
            )
            failed = worldsense.predict(item, self.model, self.root, {}, "official")
            self.model.generate_media.side_effect = RuntimeError("out of memory")
            with self.assertRaises(RuntimeError):
                worldsense.predict(item, self.model, self.root, {}, "official")
        stats = worldsense.score([row, failed], {}, "official")
        self.assertEqual(stats["score"], 50)
        self.assertEqual(stats["alignment_failures"], 1)

    def test_sidecar_frame_selection(self):
        self.assertEqual(mcq._times(2.8, 3), [0.0, 1.0])
        self.assertEqual(mcq._times(12, 3), [2.0, 6.0, 10.0])

    def test_omnivideo_formats(self):
        qa = {
            "options": ["A.One", "B.Two", "C.Three", "D.Four"],
            "question": "How many?",
            "question_type": "counting",
            "audio_type": "Speech",
            "correct_option": "D",
        }
        self.dump([dict(qa, video="videos/clip.mp4", duration="30:01")])
        (flat,) = omnivideobench.samples(self.root, {}, "official")
        self.dump([{"video": "clip", "duration": "30:01", "questions": [qa]}])
        (grouped,) = omnivideobench.samples(self.root, {}, "official")
        self.assertEqual(flat, grouped)
        self.model.generate.return_value = "D.Four"
        row = omnivideobench.predict(flat, self.model, self.root, {}, "official")
        self.assertEqual(self.model.generate.call_args.kwargs["audio_chunk_length"], -1)
        self.assertEqual(
            omnivideobench.score([row], {}, "official")["subtasks"]["duration/>30"], 100
        )
        self.assertIsNone(omnivideobench._extract("Based on the clip ..."))
        self.assertEqual(omnivideobench._duration("01:00"), "0-1")

    def test_lvomnibench_weighted_groups(self):
        qa = {
            "video_id": "clip",
            "question": "How many?",
            "options": ["A. One", "B. Two"],
            "correct_option": "B",
            "question_type": "Counting",
            "difficulty": "High",
            "audio_type": "Speech",
            "video_category": "Games",
        }
        self.dump(
            [
                dict(qa, question_id="0001"),
                dict(qa, question_id="0002"),
                dict(qa, question_id="0003", difficulty="Low", question_type="Temporal Inference"),
            ]
        )
        self.model.generate.side_effect = ["The answer is B", "B.", ""]
        rows = [
            lvomnibench.predict(x, self.model, self.root, {}, "official")
            for x in lvomnibench.samples(self.root, {}, "official")
        ]
        stats = lvomnibench.score(rows, {}, "official")
        self.assertEqual(stats["score"], 200 / 3)
        self.assertEqual(stats["subtasks"]["group/Perception"], 100)
        self.assertEqual(stats["subtasks"]["difficulty/Low"], 0)
        self.assertEqual(stats["unparsed"], 1)
        self.assertEqual(
            self.model.generate.call_args.kwargs["audio_sampling"], "duration_adaptive_pm1"
        )
        self.assertEqual(lvomnibench._extract("probably D or C"), "C")
