"""Preflight tests that run on a CPU without importing any model code."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from demos.__main__ import main
from demos.model.load import model_root


class StartupTests(unittest.TestCase):
    def test_missing_model_never_uses_an_old_checkpoint_or_download(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(
            ValueError, "REALTIME_VENUS_MODEL_PATH"
        ):
            model_root()

    def test_merged_assets_and_shards_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "模型 directory"
            root.mkdir()
            with patch.dict(os.environ, {"REALTIME_VENUS_MODEL_PATH": str(root)}):
                (root / "assets/reference").mkdir(parents=True)
                (root / "assets/token2wav").mkdir()
                for name in ("config.json", "tokenizer.json", "assets/reference/HT_ref_audio.wav"):
                    (root / name).touch()
                index = root / "model.safetensors.index.json"
                index.write_text(json.dumps({"weight_map": {"talker.test": "a.safetensors"}}))
                with self.assertRaisesRegex(ValueError, "shards"):
                    model_root()
                (root / "a.safetensors").touch()
                self.assertEqual(model_root(), root.resolve())
                (root / "assets/reference/HT_ref_audio.wav").unlink()
                with self.assertRaisesRegex(ValueError, "HT_ref_audio"):
                    model_root()

    def test_invalid_web_options_fail_before_binding(self):
        for options in (["--port", "0"], ["--model-port", "65536"], ["--port", "19325"],
                        ["--workspace", " "]):
            with patch("sys.argv", ["demos", "web", *options]), patch("sys.stderr"), \
                    self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)

    def test_web_does_not_read_the_model_or_inherit_a_workspace(self):
        with patch("sys.argv", ["demos", "web"]), patch("demos.server.host.run") as run, \
                patch("demos.model.load.model_root", side_effect=AssertionError):
            main()
            args = run.call_args.args[0]
            self.assertIsNone(args.workspace)
            self.assertFalse(args.codex_network)
