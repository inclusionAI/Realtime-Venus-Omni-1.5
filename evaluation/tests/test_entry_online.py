"""Verify the actual Online dispatcher up to the final GPU or judge process."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_eval
import online_eval


class OnlineEntryTest(unittest.TestCase):
    def test_native_and_unified_launchers(self):
        # Supply all binding types locally. Only the dispatcher reads these fixtures.
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            root = Path(tmp).resolve()
            config = root / "settings.json"
            values = {}
            for suite in online_eval.SUITES:
                for key, contract in online_eval.read(suite / "bindings.json").items():
                    if key not in ("python", "model", "benchmark_root"):
                        values[key] = "0" * 64 if contract["kind"] == "sha256" else "fixture"
            model = root / "checkpoint"
            config.write_text(json.dumps({"work_directory": "work", "bindings": values, "model": str(model)}))

            def capture(cmd):
                with patch.object(sys, "argv", list(map(str, cmd))), \
                        patch.object(online_eval, "runtime_environment", return_value={}), \
                        patch.object(subprocess, "run") as child:
                    online_eval.main()
                child.assert_called_once()
                args = child.call_args.args[0]
                cwd = child.call_args.kwargs["cwd"]
                self.assertTrue((cwd / args[1]).is_file(), args)
                files = {}
                for path in cwd.rglob("*"):
                    if path.is_file():
                        files[str(path.relative_to(cwd))] = hashlib.sha256(path.read_bytes()).hexdigest()
                return args, cwd, files

            for suite in ("omni-online", "audio-online"):
                for alias, bench in run_eval.SUITES[suite].items():
                    for stage, action in (("infer", "run"), ("score", "score"), ("score-smoke", "score")):
                        if bench == "pa-delegate" and action == "score":
                            continue  # The native profile only provides inference.
                        with self.subTest(bench=bench, stage=stage), redirect_stdout(io.StringIO()):
                            extra = ["--", "--smoke"] if stage == "score-smoke" else []
                            expected = capture(["online_eval.py", action, "--bench", bench, "--config", config, *extra])
                            if extra:
                                self.assertEqual(expected[0][-1], "--smoke")
                            calls = []

                            def launch(cmd, **kwargs):
                                self.assertEqual(Path(cmd[1]), Path(online_eval.__file__))
                                calls.append(capture(cmd[1:]))

                            argv = ["run_eval.py", "--suite", suite, "--bench", alias,
                                    "--stage", stage, "--config", str(config)]
                            with patch.object(sys, "argv", argv), patch.object(subprocess, "run", side_effect=launch), \
                                    patch.dict(os.environ, REALTIME_VENUS_MODEL_PATH=str(model)):
                                self.assertEqual(run_eval.main(), 0)
                            self.assertEqual(calls, [expected])
                            self.assertEqual(list(root.glob(".venus-*")), [])

    def test_smoke_ignores_full_only_score_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "settings.json"
            config.write_text(json.dumps({"work_directory": "work", "benchmarks": {
                "fdbv3": {"score_command": ["full-score"]}}}))
            argv = ["online_eval.py", "score", "--bench", "fdbv3", "--config", str(config)]
            for flags in ([], ["--", "--smoke"]):
                with patch.object(sys, "argv", argv + flags), \
                        patch.object(online_eval, "runtime_environment", return_value={}), \
                        patch.object(subprocess, "run") as child:
                    online_eval.main()
                cmd = child.call_args.args[0]
                if flags:
                    self.assertEqual(cmd[1], "code/score.py")
                    self.assertEqual(cmd[-1], "--smoke")
                else:
                    self.assertEqual(cmd, ["full-score"])

    def test_omniinteract_writes_observation_receipt(self):
        import runpy
        from unittest.mock import MagicMock

        src = run_eval.ROOT / "omni/online/runners/omniinteract/code/observe.py"
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            paths = {k: tmp for k in ("D", "L", "P", "X", "F")}
            mode = "aligned"
            audio = MagicMock()
            scoring_inputs = MagicMock()
            scoring_inputs.scoring_rows.return_value = [dict(approx_duration=1, sample_id="cached", output_name="a")]
            cached = Path(tmp) / "bounded" / mode / "cached"
            cached.mkdir(parents=True)
            (cached / "item.json").touch()
            modules = {"audio": audio, "prepare": MagicMock(), "word_timing": MagicMock(),
                       "scoring_inputs": scoring_inputs}
            with patch.dict(os.environ, paths), patch.dict(sys.modules, modules), \
                    patch.object(sys, "argv", [str(src), mode, "0", "1"]):
                runpy.run_path(str(src), run_name="__main__")
            receipt, record = audio.save.call_args.args
            self.assertEqual(receipt.name, mode + ".0.done")
            self.assertGreater(record["finished"], 0)
            with patch.dict(os.environ, paths), patch.dict(sys.modules, modules), \
                    patch.object(sys, "argv", [str(src), "asr", "0", "1"]):
                with self.assertRaises(ValueError):
                    runpy.run_path(str(src), run_name="__main__")
