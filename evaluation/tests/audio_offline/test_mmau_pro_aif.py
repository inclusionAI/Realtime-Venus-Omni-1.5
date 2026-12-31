import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from audio_eval.cli import main
from audio_eval.media import input_fingerprint, load_rows
from audio_eval.public_data import score


class AifScoringTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.script = root / "evaluator.py"
        self.script.write_text("""
raise AssertionError("Module initialization would download data")

def helper(response, prefix):
    return re.match(re.escape(prefix), response) is not None

def evaluate_aif_sample(response, sample_data):
    if sample_data["task_identifier"] == "sentence":
        return len(sent_tokenize(response)) == 1
    return helper(response, sample_data["kwargs"]["prefix"] + sample_data["prompt_transcription"])
""")
        self.source = root / "source.json"
        self.labels = root / "labels.jsonl"
        self.predictions = root / "predictions.json"
        self.output = root / "aif.json"
        self.rows = [dict(id=i, category="instruction following", task_identifier="prefix",
                          kwargs={"prefix": "Say "}, question="Hello") for i in ("a", "b")]
        self.source.write_text(json.dumps(self.rows))
        (root / "clip.wav").write_bytes(b"clip")
        refs = [dict(benchmark="mmau_pro", sample_id=i, choices=[], WavPath="clip.wav") for i in ("b", "a")]
        self.labels.write_text("".join(json.dumps(row) + "\n" for row in refs))
        digest = input_fingerprint(load_rows(self.labels, "", 0))
        self.predictions.with_suffix(".metadata.json").write_text(json.dumps({"dataset_sha256": digest}))
        for row in refs:
            row["dataset_sha256"] = digest
        self.predictions.write_text(json.dumps([dict(refs[0], prediction="Hello"),
                                                dict(refs[1], prediction="Say Hello")]))

    def run_score(self):
        score("mmau_pro", self.labels, self.predictions, self.output,
              public_source=[self.source], aif_evaluator=self.script)

    def test_cli_uses_script_functions_and_public_order(self):
        args = ["audio-eval", "score", "--bench", "mmau_pro", "--labels", str(self.labels),
                "--predictions", str(self.predictions), "--public-source", str(self.source),
                "--aif-evaluator", str(self.script), "--output", str(self.output)]
        with patch.object(sys, "argv", args), patch.dict(sys.modules, {"nltk": None, "nltk.tokenize": None}):
            main()
        report = json.loads(self.output.read_text())
        self.assertEqual(report["sample_ids"], ["a", "b"])
        self.assertEqual(report["evaluator_sha256"], hashlib.sha256(self.script.read_bytes()).hexdigest())
        self.assertEqual(report["category_results"]["instruction following"],
                         dict(type="aif", count=2, success_rate=0.5, results=[True, False]))

    def test_mixed_or_incomplete_source_is_rejected(self):
        self.rows[1]["category"] = "open-ended"
        self.source.write_text(json.dumps(self.rows))
        with self.assertRaisesRegex(ValueError, "instruction following"):
            self.run_score()
        self.source.write_text(json.dumps(self.rows[:1]))
        with self.assertRaisesRegex(ValueError, "same split"):
            self.run_score()
        self.assertFalse(self.output.exists())

    def test_sentence_rules_require_offline_tokenizer(self):
        self.rows[0]["task_identifier"] = "sentence"
        self.source.write_text(json.dumps(self.rows))
        with patch.dict(sys.modules, {"nltk.tokenize": None}), self.assertRaisesRegex(RuntimeError, "NLTK_DATA"):
            self.run_score()
        self.assertFalse(self.output.exists())

    def test_default_export_still_requires_parquet(self):
        with self.assertRaisesRegex(ValueError, "parquet"):
            score("mmau_pro", self.labels, self.predictions, self.output, public_source=[self.source])
        self.assertFalse(self.output.exists())

    def test_reject_missing_metadata_and_mixed_predictions(self):
        metadata = self.predictions.with_suffix(".metadata.json")
        predictions = json.loads(self.predictions.read_text())
        predictions[0]["dataset_sha256"] = "other split"
        self.predictions.write_text(json.dumps(predictions))
        with self.assertRaisesRegex(ValueError, "fingerprint differs"):
            self.run_score()
        metadata.unlink()
        with self.assertRaisesRegex(ValueError, "prediction metadata"):
            self.run_score()
        self.assertFalse(self.output.exists())

    def test_reject_different_public_answers(self):
        self.rows[0]["answer"] = "different"
        self.source.write_text(json.dumps(self.rows))
        with self.assertRaisesRegex(ValueError, "choices or answer"):
            self.run_score()
        self.assertFalse(self.output.exists())
