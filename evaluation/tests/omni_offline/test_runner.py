"""Exercise the public entry point without model weights, every path is temporary."""

import io
import json
import shutil
import sys
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from omni_eval import cli
from omni_eval.media import PreparedMedia, _uniform_cap
from omni_eval.model import Engine, adapter_mode, messages
from omni_eval.storage import Store


class RunnerTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "new folder"
        self.base = self.root / "weights"
        self.base.mkdir(parents=True)
        (self.base / "config.json").write_text("{}")
        self.dataset = self.root / "input"
        (self.dataset / "videos").mkdir(parents=True)
        (self.dataset / "videos" / "clip.mp4").touch()
        self.items = [
            {
                "question_id": str(i),
                "video_id": "clip",
                "question": "What was the first sound?",
                "options": ["A. A bell", "B. A drum", "C. A voice", "D. Music"],
                "correct_option": "A" if i % 2 else "D",
                "difficulty": "easy",
                "question_type": "Sound Inference",
                "audio_type": "music",
                "video_category": "music",
            }
            for i in range(5)
        ]
        (self.dataset / "data.json").write_text(json.dumps(self.items))
        self.config = {
            "model": {"path": "weights"},
            "benchmarks": {"lvomnibench": {"root": "input"}},
            "output": "out",
        }
        self.cfg = self.root / "settings.json"
        self.cfg.write_text(json.dumps(self.config))
        self.dest = self.root / "out" / "lvomnibench" / "official"
        self.factory = Mock()
        self.factory.return_value.generate.return_value = "A"

    def invoke(self, command, *more):
        args = cli.parse_args([command, "--config", str(self.cfg), "--bench", "lvomnibench", *more])
        with redirect_stdout(io.StringIO()):
            cli.run(args, self.factory)

    def test_incomplete_change_shards_resume_and_relocate(self):
        self.invoke("check")
        self.factory.assert_not_called()
        self.invoke("run", "--rank", "1", "--shards", "2")
        with self.assertRaisesRegex(ValueError, "3 of 5"):
            self.invoke("score")
        self.invoke("run")
        self.invoke("collect")
        self.assertEqual(self.factory.return_value.generate.call_count, 5)
        self.factory.reset_mock()
        moved = self.root.with_name("portable")
        shutil.move(self.root, moved)
        self.cfg = moved / self.cfg.name
        self.invoke("run")
        self.factory.assert_not_called()
        self.invoke("score")
        folder = moved / self.dest.relative_to(self.root)
        rows = [
            json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()
        ]
        self.assertEqual([row["id"] for row in rows], list(map(str, range(5))))
        self.assertEqual(json.loads((folder / "scores.json").read_bytes())["score"], 40)
        for path in folder.rglob("*"):
            if path.is_file():
                self.assertNotIn(str(moved.parent), path.read_text())

    def test_updated_annotations_or_weights_cannot_mix(self):
        self.invoke("run")
        self.items[0]["question"] = "What plays last?"
        (self.dataset / "data.json").write_text(json.dumps(self.items))
        with self.assertRaises(ValueError):
            self.invoke("score")
        with self.assertRaises(ValueError):
            self.invoke("run")
        self.invoke("run", "--limit", "1")
        (self.base / "config.json").write_text('{"changed":true}')
        with self.assertRaises(ValueError):
            self.invoke("run", "--limit", "1")

    def test_failure_leaves_only_committed_items(self):
        self.factory.return_value.generate.side_effect = ["A", RuntimeError("interrupted")]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.invoke("run")
        self.assertEqual(len(list((self.dest / "items").glob("*.json"))), 1)
        self.factory.return_value.generate.side_effect = None
        self.invoke("run")
        self.assertEqual(self.factory.return_value.generate.call_count, 6)

    def test_wrong_binary_on_path(self):
        banner = SimpleNamespace(stdout="ffmpeg version test")
        with patch("omni_eval.cli.subprocess.run", return_value=banner):
            cli.check_tools("streamingbench")
            with self.assertRaisesRegex(RuntimeError, "ffprobe"):
                cli.check_tools("proactivevideoqa")

    def test_both_windows(self):
        jobs = list(cli.jobs("all", "both"))
        self.assertEqual(len(jobs), 10)
        self.assertEqual({b for b, w in jobs if w == "recent16"}, {"streamingbench", "ovobench"})
        for name, _ in jobs:
            module = __import__("omni_eval.benchmarks." + name, fromlist=["samples"])
            for func in ("samples", "predict", "score"):
                self.assertTrue(callable(getattr(module, func)))

    def test_invalid_and_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            cli.load_inputs(
                SimpleNamespace(samples=lambda *_: [{"id": "same"}] * 2),
                self.root,
                {},
                "official",
                None,
            )
        store = Store(self.dest, {}, "key")
        store.save("nested/question", {"answer": "B"})
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            store.save("nested/question", {"answer": "A"})
        self.assertEqual(store.load("nested/question")["answer"], "B")


class EngineTest(unittest.TestCase):
    def test_modes(self):
        path = Path("lora")
        self.assertEqual(adapter_mode("daily_omni", path), "delta")
        self.assertEqual(adapter_mode("omnipro", path), "merge")
        self.assertEqual(adapter_mode("lvomnibench", path), "runtime")
        self.assertEqual(adapter_mode("worldsense", None), "base")

    def test_video_only_messages(self):
        media = PreparedMedia(Path("clip.mp4"), None, [0, 1], ["f0", "f1"], None, 2)
        self.assertEqual(messages(media, "Q"), [{"role": "user", "content": ["f0", "f1", "Q"]}])

    def test_input_and_state_restoration(self):
        backend = Mock()
        backend.model = None
        backend.config.audio_chunk_length = 1.0
        backend.chat.return_value = (" A ", None)
        media = PreparedMedia(Path("clip.mp4"), None, [0, 1], ["f0", "f1"], ["a0", "a1"], 2)
        with (
            patch("omni_eval.model.load_model", return_value=backend),
            patch.dict(sys.modules, {"torch": SimpleNamespace(inference_mode=nullcontext)}),
        ):
            engine = Engine(Path("base"))
            self.assertEqual(engine.generate_media(media, "Q"), "A")
            call = backend.chat.call_args.kwargs
            backend.get_sys_prompt.assert_not_called()
            self.assertNotIn("system_prompt", call)
            self.assertEqual(
                call["msgs"], [{"role": "user", "content": ["f0", "a0", "f1", "a1", "Q"]}]
            )
            self.assertFalse(call["enable_thinking"])
            self.assertFalse(call["do_sample"])
            backend.chat.side_effect = RuntimeError("decode failed")
            with self.assertRaisesRegex(RuntimeError, "decode failed"):
                engine.generate_media(media, "Q", audio_chunk_length=-1.0)
            self.assertEqual(backend.config.audio_chunk_length, 1.0)

    def test_uniform_cap(self):
        self.assertEqual(_uniform_cap(list(range(17)), 3), [0, 8, 16])
