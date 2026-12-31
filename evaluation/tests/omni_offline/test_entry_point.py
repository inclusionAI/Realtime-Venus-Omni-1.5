"""Compare the root launcher with the native CLI using only temporary CPU fixtures."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]


class EntryPointTest(unittest.TestCase):
    def test_native_and_launcher_match_and_resume(self):
        tmp = TemporaryDirectory(prefix="omni entry ")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "weights").mkdir()
        (root / "weights/config.json").write_text("{}")
        (root / "videos").mkdir()
        (root / "videos/clip.mp4").touch()
        item = {
            "video_id": "clip",
            "question": "What sound?",
            "options": ["A. Bell", "B. Drum"],
            "question_type": "Sound Inference",
            "difficulty": "easy",
            "audio_type": "music",
            "video_category": "music",
        }
        rows = [dict(item, question_id=i, correct_option=c) for i, c in enumerate("ABA")]
        (root / "data.json").write_text(json.dumps(rows))
        config = {
            "model": {"path": "weights"},
            "benchmarks": {"lvomnibench": {"root": "."}},
            "output": "native",
        }
        (root / "settings.json").write_text(json.dumps(config))
        # Patch the engine only inside the test's child interpreters.
        (root / "sitecustomize.py").write_text(
            "from omni_eval.model import Engine\n"
            "def generate(*args, **kwargs):\n"
            "    with open('calls', 'a') as log:\n"
            "        log.write('A')\n"
            "    return 'A'\n"
            "Engine.__init__ = lambda *args, **kwargs: None\n"
            "Engine.generate = generate\n"
        )
        paths = [root, REPO / "model", REPO / "omni/offline"]
        env = {
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            "PYTHONPATH": os.pathsep.join(map(str, paths)),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
        }
        args = ["--config", "settings.json", "--bench", "lvomnibench", "--limit", "2"]

        def run(*cmd):
            result = subprocess.run(
                [*cmd, *args], cwd=root, env=env, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        for stage in ("run", "score"):
            run(sys.executable, "-m", "omni_eval", stage)
        launcher = ["bash", REPO / "run_eval.sh", "--suite", "omni-offline", "--output-dir", "new"]
        run(*launcher)
        folder = Path("lvomnibench/official/first-2")
        expected, actual = root / "native" / folder, root / "new" / folder
        for file in ("manifest.json", "predictions.jsonl", "scores.json"):
            self.assertEqual((actual / file).read_bytes(), (expected / file).read_bytes())
        self.assertEqual(json.loads((actual / "scores.json").read_bytes())["score"], 50)
        self.assertEqual((root / "calls").read_text(), "AAAA")
        # Resume a partial native store, then check that a complete store skips inference.
        missing = next((expected / "items").glob("*.json"))
        missing.unlink()
        resume = ["bash", REPO / "run_eval.sh", "--suite", "omni-offline", "--stage", "infer"]
        run(*resume)
        self.assertEqual(missing.read_bytes(), (actual / "items" / missing.name).read_bytes())
        run(*resume)
        self.assertEqual((root / "calls").read_text(), "AAAAA")
