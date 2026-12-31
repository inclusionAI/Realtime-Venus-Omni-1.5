"""Public OmniInteract inputs and the standalone visual OmniMMI profile."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


EVAL = Path(__file__).resolve().parents[1]
RUNNERS = EVAL / "omni/online/runners"
INTERACT = RUNNERS / "omniinteract/code"


class PublicInputsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_manifest_matches_inference_and_rejects_invalid_release(self):
        with patch.dict(sys.modules), patch.object(sys, "path", [str(INTERACT), *sys.path]):
            sys.modules.pop("protocol", None)
            sys.modules.pop("runner", None)
            import protocol
            protocol.MANIFEST = self.root / "inputs.json"
            from runner import select_samples
            collect = runpy.run_path(str(INTERACT / "prepare_manifest.py"))["collect"]

        for subset, count in protocol.SCENE_COUNTS.items():
            base = self.root / subset
            entries = []
            for index in range(1, count + 1):
                nested = subset == "1qna"
                name = f"{index:04}"
                video = Path("videos_bench/set" if nested else "videos") / (name + ".mp4")
                label = Path("annotations/set" if nested else "annotations") / (name + ".json")
                for path in (base / video, base / label):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                entries.append(dict(video=str(video), annotation=str(label), scene_type="multi_turn"))
            if subset != "1qna":
                protocol.save(base / "video_json_map.json", dict(entries=entries))

        with patch("subprocess.check_output", return_value="1.25"):
            rows = collect(self.root, "ffprobe")
            protocol.save(protocol.MANIFEST, rows)
            self.assertEqual(len(select_samples([])), 250)
            pilot, = select_samples(["1q1a/videos__0064"])
            self.assertEqual(pilot["video"], "1q1a/videos/0064.mp4")
            self.assertEqual(pilot["approx_duration"], 1.25)
            self.assertEqual(rows[-1]["video"], "1qna/videos_bench/set/0040.mp4")
            (base / label).unlink()
            with self.assertRaisesRegex(ValueError, "Missing or invalid"):
                collect(self.root, "ffprobe")
            mapping = self.root / "1q1a/video_json_map.json"
            data = protocol.read(mapping)
            data["entries"].append(data["entries"][0])
            protocol.save(mapping, data)
            with self.assertRaisesRegex(ValueError, "150 unique"):
                collect(self.root, "ffprobe")

    def test_openmmi_prepares_without_a_runtime_checkout(self):
        cfg = self.root / "config.json"
        cfg.write_text(json.dumps(dict(work_directory=str(self.root / "work"),
                                       bindings=dict(run_name_033="local", work_path_005="cache"))))
        subprocess.run([sys.executable, "-B", str(EVAL / "online_eval.py"), "prepare",
                        "--bench", "openmmi", "--config", str(cfg)], check=True, capture_output=True)
        source = self.root / "work/openmmi/source"
        self.assertTrue((source / "code/venus_cache.py").is_file())
        self.assertTrue((source / "dependencies/omnimmi_duplex/visual.py").is_file())
        prompt = RUNNERS / "interactionbench/dependencies/runner/venus_system_prompt.txt"
        self.assertIn(str(prompt), (source / "code/replay.py").read_text())
        self.assertIn("Streaming unit duration: 500 ms.", prompt.read_text())

    def test_openmmi_frame_retirement_keeps_the_question(self):
        replay = runpy.run_path(str(RUNNERS / "openmmi/dependencies/omnimmi_duplex/visual.py"))["VisualReplay"]
        config = SimpleNamespace(sliding_window_mode="basic", basic_window_high_tokens=8000,
                                 basic_window_low_tokens=6000)
        decoder = SimpleNamespace(_window_enabled=True, _window_config=config, _unit_history=[],
                                  _system_preserve_length=2, _drop_next_unit=None, _total_dropped_units=0,
                                  cache=["system", "prompt"])
        decoder.get_cache_length = lambda: len(decoder.cache)
        decoder._slice_cache = lambda a, b, clone: decoder.cache[a:b]
        decoder._reindex_rope_for_cache = lambda part, old, new, length: part
        decoder._concat_caches = lambda left, right: (left or []) + right
        duplex = SimpleNamespace(model=SimpleNamespace(), decoder=decoder,
                                 prepare=lambda prefix_system_prompt: "<|im_start|>system\nhello<|im_end|>")
        engine = replay(duplex, "hello", 16)
        engine.question_span = (3, 4)
        decoder.cache += ["frame0", "question", "frame1"]
        decoder._unit_history = [dict(length=2), dict(length=1)]
        decoder.generated_tokens = [42, 43]
        decoder.generated_special_tokens = [1]
        engine.generated = [(1, 1), (1, 0)]
        engine.drop(1)
        self.assertEqual(decoder.cache, ["system", "prompt", "question", "frame1"])
        self.assertEqual(decoder._system_preserve_length, 3)
        self.assertEqual(decoder.generated_tokens, [43])
        self.assertFalse(decoder.generated_special_tokens)
        engine.close()
        self.assertIsNone(decoder._drop_next_unit)
