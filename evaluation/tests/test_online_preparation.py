"""Check the public streaming input path without loading a checkpoint or contacting a judge."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave
import zipfile


ROOT = Path(__file__).resolve().parents[1]


class OnlinePreparationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.env = os.environ.copy()
        self.env.pop("REALTIME_VENUS_MODEL_PATH", None)
        self.env.pop("PYTHONPATH", None)

    def call(self, *args):
        run = subprocess.run([sys.executable, "-B", *args], cwd=ROOT, env=self.env,
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        return run.stdout.strip()

    def prepare(self, profile, config):
        return Path(self.call("online_eval.py", "prepare", "--bench", profile, "--config", config))

    def test_model_defaults_match_main_guide(self):
        for filename in ("online.config.example.json", "online.fdbv3.config.example.json"):
            cfg = json.loads((ROOT / filename).read_bytes())
            self.assertEqual((ROOT / cfg["model"]).resolve(), ROOT.parent / "weights/model")

    def test_omnilife_public_inputs_for_both_modes(self):
        data = self.root / "sources/OmniLife"
        (data / "protocol").mkdir(parents=True)
        (data / "task_audio").mkdir()
        audio = data / "task_audio/0.wav"
        with wave.open(str(audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(bytes(32))
        digest = hashlib.sha256(audio.read_bytes()).hexdigest()
        for i in range(1, 331):
            (audio.parent / f"{i}.wav").write_bytes(audio.read_bytes())
        cases, tasks = {}, {}
        scenes = ["case_id,task_zh,video_path"]
        with zipfile.ZipFile(data / "media.zip", "w") as archive:
            for i in range(400):
                case, task = str(i), f"Task {i % 331}"
                n = 0 if i < 103 else 1 + (i < 306)
                cases[case] = dict(task_zh=task, required_events=[{}] * n,
                                   media_end_s=1, annotation_end_s=1)
                tasks[case] = dict(task_zh=task, wav=f"task_audio/{i % 331}.wav", samples=16, sha256=digest)
                video = data / f"{i}.mp4"
                video.write_bytes(b"fixture")
                archive.write(video, video.name)
                scenes.append(f"{case},{task},{video.name}")
        (data / "scenes.csv").write_text("\n".join(scenes))
        (data / "protocol/streaming-scoring.json").write_text(json.dumps(dict(cases=cases)))
        (data / "protocol/semantic-judge.json").write_text("{}")
        (data / "task_audio/index.json").write_text(json.dumps(dict(cases=tasks)))
        catalog, config = self.root / "input.jsonl", self.root / "omnilife.local.json"
        self.call("omni/online/prepare_omnilife.py", "--benchmark-root", self.root, "--output", catalog,
                  "--config", config)
        self.assertEqual(len(catalog.read_text().splitlines()), 400)
        self.assertNotIn("required_events", catalog.read_text())
        cfg = json.loads(config.read_bytes())
        self.assertEqual(cfg["bindings"]["sha256_093"], hashlib.sha256(catalog.read_bytes()).hexdigest())
        cfg["work_directory"] = "work"
        config.write_text(json.dumps(cfg))
        for mode in ("text", "speech"):
            runner = self.prepare("omni-life/" + mode, config)
            self.assertTrue((runner / mode / "venus_cache.py").is_file())
            self.assertTrue((runner / "dependencies/runner/runtime/adapters/native_duplex_session_state.py").is_file())
            worker = (runner / mode / "omnilife_native_worker.py").read_text()
            self.assertIn(str(catalog), worker)
            self.assertIn(cfg["bindings"]["sha256_093"], worker)
            self.assertNotIn("__VENUS_", worker)

    def test_vision_profiles_need_no_private_runtime_directories(self):
        cfg = self.root / "config.json"
        cfg.write_text(json.dumps({"work_directory": "work", "bindings": {"omniinteract_manifest": "manifest.json"}}))
        for profile in ("openmmi", "vispeak", "omniinteract"):
            folder = self.prepare(profile, cfg)
            self.assertTrue((folder / "code/venus_cache.py").is_file())
            self.assertTrue(folder.is_relative_to(self.root))
            self.assertIn("scratch", (folder / "code/env.sh").read_text())
