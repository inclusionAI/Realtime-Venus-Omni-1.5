"""Exercise the Audio Offline entry point without loading a checkpoint."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "mmau_test": ("mmau_test_mini.jsonl", "mmau.jsonl"),
    "mmar": ("mmar.jsonl", "mmar.jsonl"),
    "mmsu": ("mmsu.jsonl", "mmsu.jsonl"),
    "mmau_pro": ("mmau_pro.jsonl", "mmau_pro.jsonl"),
    "speech_cmmlu": ("speech_cmmlu.jsonl", "speech_cmmlu.jsonl"),
}

# Only the inference children need stand-ins for the optional GPU/audio packages.
# Leave the inference parser, data path, message builder and storage unmodified.
CPU_RUNTIME = """
import sys
if "audio_eval.inference" in sys.orig_argv:
    from unittest.mock import MagicMock
    for name in ("torch", "tqdm", "librosa", "transformers", "venus_model", "venus_model.whisper"):
        sys.modules[name] = MagicMock()
    sys.modules["torch"].cuda.is_available.return_value = True
    sys.modules["tqdm"].tqdm.side_effect = lambda it: it
    sys.modules["librosa"].load.return_value = ([0.0], 16000)
    model = sys.modules["venus_model"].load_checkpoint.return_value.eval.return_value.to.return_value
    model.chat.return_value = ["B"]
"""


class AudioEntryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        self.config = self.folder / "config.json"
        self.config.write_text('{"model_path": "old", "output_dir": "results", "audio_dir": "clips"}')
        self.env = {
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            "PYTHONPATH": os.pathsep.join(map(str, [self.folder, ROOT / "audio/offline"])),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "SHAREGPT_DIR": str(self.folder),
            "REALTIME_VENUS_MODEL_PATH": str(self.folder / "new model"),
        }

    def invoke(self, *args):
        return subprocess.run(
            ["bash", ROOT / "run_eval.sh", "--suite", "audio-offline",
             "--config", self.config, *args],
            env=self.env, cwd=self.folder, text=True, capture_output=True,
        )

    def test_all_audio_stages(self):
        (self.folder / "sitecustomize.py").write_text(CPU_RUNTIME)
        Path(self.env["REALTIME_VENUS_MODEL_PATH"]).mkdir()
        audio = self.folder / "clips" / "silent.wav"
        audio.parent.mkdir()
        with wave.open(str(audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(bytes(320))
        for task, (labels, _) in FILES.items():
            row = dict(benchmark=task, sample_id="1", choices=["cat", "dog"],
                       WavPath=audio.name, answer_index=0 if task == "mmar" else 1)
            (self.folder / labels).write_text(json.dumps(row) + "\n")

        check = self.invoke("--bench", "all", "--stage", "check")
        self.assertEqual(check.returncode, 0, check.stderr)
        for task in FILES:
            self.assertIn(f"[{task}] check passed", check.stdout)
        out = self.folder / "results"
        self.assertFalse(out.exists())

        result = self.invoke("--bench", "mmau", "mmar", "mmsu", "mmau-pro", "speech-cmmlu",
                             "--stage", "infer")
        self.assertEqual(result.returncode, 0, result.stderr)
        for task, (labels, predictions) in FILES.items():
            pred = out / task / predictions
            row = json.loads(pred.read_text())
            self.assertEqual((row["benchmark"], row["audio_path"], row["prediction"]),
                             (task, str(audio), "B"))
            meta = json.loads(pred.with_suffix(".metadata.json").read_text())
            self.assertEqual(meta["model_path"], self.env["REALTIME_VENUS_MODEL_PATH"])
            self.assertEqual(meta["data_file"], str(self.folder / labels))
            self.assertEqual((meta["batch_size"], meta["max_new_tokens"], meta["num_beams"]), (1, 32, 1))
            self.assertEqual(meta["system_prompt"], "You are a helpful assistant.")
            self.assertEqual((meta["do_sample"], meta["enable_thinking"]), (False, False))
            self.assertFalse((pred.parent / "accuracy.json").exists())

        result = self.invoke("--bench", "mmau", "mmar", "mmsu", "speech-cmmlu", "--stage", "score")
        self.assertEqual(result.returncode, 0, result.stderr)
        for task in FILES.keys() - {"mmau_pro"}:
            score = json.loads((out / task / "accuracy.json").read_text())
            self.assertEqual((score["samples"], score["correct"]), (1, 0 if task == "mmar" else 1))

        result = self.invoke("--bench", "mmau-pro", "--stage", "score")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MMAU-Pro needs the upstream scorer", result.stderr)
        # Confirm the native scorer rejects this split without public metadata.
        pro = out / "mmau_pro"
        native = subprocess.run(
            [sys.executable, "-m", "audio_eval", "score", "--bench", "mmau_pro",
             "--labels", "mmau_pro.jsonl", "--predictions", pro / "mmau_pro.jsonl",
             "--output", pro / "accuracy.json"],
            env=self.env, cwd=self.folder, text=True, capture_output=True,
        )
        self.assertNotEqual(native.returncode, 0)
        self.assertIn("Use --public-source", native.stderr)
        self.assertFalse((pro / "accuracy.json").exists())

    def test_infer_overrides_and_native_task_names(self):
        result = self.invoke("--bench", "mmau-pro", "speech-cmmlu", "--stage", "infer",
                             "--output-dir", "my runs", "--limit", "2", "--gpus", "3", "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        command, = [shlex.split(line) for line in result.stdout.splitlines() if line.startswith("+ ")]
        self.assertIn("CUDA_VISIBLE_DEVICES=3", command)
        self.assertEqual(command[command.index("audio_eval") + 1], "run")
        start = command.index("--bench") + 1
        self.assertEqual(command[start:start + 2], ["mmau_pro", "speech_cmmlu"])
        for option, value in [
            ("--model_path", self.env["REALTIME_VENUS_MODEL_PATH"]),
            ("--sharegpt_dir", self.env["SHAREGPT_DIR"]),
            ("--output_dir", str(self.folder / "my runs")),
            ("--limit", "2"),
        ]:
            self.assertEqual(command[command.index(option) + 1], value)
        self.assertFalse((self.folder / "my runs").exists())

    def test_refuse_partial_score(self):
        result = self.invoke("--bench", "mmau", "--stage", "score", "--limit", "2")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("prepare --limit", result.stderr)

    def test_same_path_inputs_require_fresh_predictions(self):
        (self.folder / "sitecustomize.py").write_text(CPU_RUNTIME)
        Path(self.env["REALTIME_VENUS_MODEL_PATH"]).mkdir()
        audio = self.folder / "clips" / "sample.wav"
        audio.parent.mkdir()

        def wav(value):
            with wave.open(str(audio), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(bytes([value, 0]) * 160)

        wav(0)
        labels = self.folder / "mmau_test_mini.jsonl"
        row = dict(benchmark="mmau_test", sample_id="1", choices=["cat", "dog"],
                   WavPath=audio.name, answer_index=1)
        original = json.dumps(row) + "\n"
        labels.write_text(original)
        first = self.invoke("--bench", "mmau", "--stage", "infer")
        self.assertEqual(first.returncode, 0, first.stderr)
        resumed = self.invoke("--bench", "mmau", "--stage", "infer")
        self.assertIn("predictions already saved", resumed.stdout)

        for source in ("answers", "audio"):
            with self.subTest(source=source):
                if source == "answers":
                    labels.write_text(json.dumps(dict(row, answer_index=0)) + "\n")
                else:
                    labels.write_text(original)
                    wav(1)
                infer = self.invoke("--bench", "mmau", "--stage", "infer")
                self.assertNotEqual(infer.returncode, 0)
                self.assertIn("dataset_sha256", infer.stderr)
                score = self.invoke("--bench", "mmau", "--stage", "score")
                self.assertNotEqual(score.returncode, 0)
                self.assertIn("Prediction dataset fingerprint differs", score.stderr)
                self.assertFalse((self.folder / "results/mmau_test/accuracy.json").exists())
