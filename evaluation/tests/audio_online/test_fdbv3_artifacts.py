"""Check that FDB v3 predictions and score reports stay in sync."""

from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


CODE = Path(__file__).resolve().parents[2] / "audio/online/runners/fdbv3/code"


class FdbV3ArtifactsTest(unittest.TestCase):
    def test_scoring_cannot_overlap_inference_on_the_same_split(self):
        with TemporaryDirectory() as tmp, patch.object(sys, "path", [str(CODE), *sys.path]):
            module = runpy.run_path(str(CODE / "score.py"))
            folder = Path(tmp)
            with module["result_lock"](folder):
                with self.assertRaisesRegex(RuntimeError, "already using"):
                    module["score"](folder, folder, smoke=True)
            with module["result_lock"](folder):
                self.assertFalse((folder / "scores.json").exists())

    def test_new_predictions_invalidate_previous_score(self):
        with TemporaryDirectory() as tmp, patch.object(sys, "path", [str(CODE), *sys.path]):
            output = Path(tmp) / "smoke"
            output.mkdir()
            predictions = output / "predictions.jsonl"
            report = output / "scores.json"
            predictions.write_text("previous predictions\n")
            report.write_text('{"old": true}\n')
            audio = Path(tmp) / "travel_01_x" / "input.wav"
            processor = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa")))
            infer = runpy.run_path(str(CODE / "evaluate_native500_kv.py"))["main"]
            argv = ["infer", "--smoke", "--output-dir", tmp, "--model", tmp,
                    "--audio-root", tmp, "--upstream", tmp, "--backend", tmp]
            modules = {
                "torch": SimpleNamespace(inference_mode=nullcontext, manual_seed=lambda _: None),
                "venus_model.talker": SimpleNamespace(_vocoder_audio_io=nullcontext),
            }
            bindings = {
                "load_gold": lambda _: {},
                "recordings": lambda *_: [(audio, "travel_01")],
                "load_processor": lambda *_: (processor, None),
                "replay": lambda *_: (["{}"], []),
            }
            with patch.dict(infer.__globals__, bindings), patch.dict(sys.modules, modules), \
                    patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                infer()
            self.assertFalse(report.exists())
            self.assertEqual(json.loads(predictions.read_text())["recording"], "travel_01_x")

            score = runpy.run_path(str(CODE / "score.py"))["score"]
            scorer = SimpleNamespace(evaluate_tool_selection=lambda *_: {"score": 1},
                                     evaluate_argument_accuracy=lambda *a, **k: {"score": 1},
                                     evaluate_scenario_pass=lambda *a, **k: {"passed": True})
            judge = SimpleNamespace(called=False)
            with patch.dict(score.__globals__, {
                "load_gold": lambda _: {"travel_01": {"expected_tool_calls": [{}]}},
                "load_scorer": lambda *_: scorer,
                "Judge": lambda: judge,
            }), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "No expected tool"):
                    score(Path(tmp), output, smoke=True)
                self.assertFalse(report.exists())
                judge.called = True
                score(Path(tmp), output, smoke=True)
            self.assertEqual(json.loads(report.read_text())["predictions_sha256"],
                             sha256(predictions.read_bytes()).hexdigest())
