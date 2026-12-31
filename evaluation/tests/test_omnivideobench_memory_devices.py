"""Verify complete Memory evaluation dispatch with different device counts."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch


CODE = Path(__file__).resolve().parents[1] / "omni/online/memory/omnivideobench/code"


class MemoryDispatchTest(unittest.TestCase):
    def test_all_lanes_are_run_once_with_one_or_multiple_devices(self):
        with patch.dict(sys.modules, {"venus_merged": SimpleNamespace(merged_manifest=lambda _: {})}), \
                patch.object(sys, "path", [str(CODE), *sys.path]):
            evaluate = runpy.run_path(str(CODE / "run_logits.py"))["evaluate"]

        entries = {f"video_{i:03d}": {"qa": [None] * (2 if i < 372 else 1)} for i in range(628)}
        lanes = [list(entries)[index::16] for index in range(16)]
        for devices in ([9], [2, 9], list(range(20))):
            with self.subTest(devices=devices), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                cohort = root / "cohort.json"
                cohort.write_text(json.dumps({"entries": entries, "assignments": lanes,
                                               "smoke": ["video_000"]}))
                (root / "RUN_CONFIG.json").write_text(json.dumps({
                    "cohort": str(cohort), "checkpoint": "local", "runtime_root": str(root),
                }))
                (root / "SMOKE_VERIFIED.json").touch()
                launched = {}

                def start(cmd, *, env, **_):
                    device = int(env["CUDA_VISIBLE_DEVICES"])
                    self.assertIn(device, devices)
                    self.assertNotIn(device, launched)
                    group = [int(cmd[i + 1]) for i, value in enumerate(cmd) if value == "--lane"]
                    launched[device] = group
                    for lane in group:
                        for key in lanes[lane]:
                            (root / "logits" / (key + ".json")).touch(exist_ok=False)
                    return SimpleNamespace(pid=device + 100, poll=lambda: 0)

                def summarize(_, output):
                    self.assertEqual({file.stem for file in output.glob("*.json")}, entries.keys())
                    return {"overall": {"total": 1000}}

                with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, devices))), \
                        patch.object(subprocess, "check_output",
                                     return_value="".join(f"{card}, 100, 96000\n" for card in range(20))), \
                        patch.object(subprocess, "Popen", side_effect=start), \
                        patch.object(time, "sleep"), \
                        patch.dict(evaluate.__globals__, {"summarize": summarize}), \
                        patch("builtins.print"):
                    evaluate(root, root, smoke_only=False)

                self.assertEqual(len(launched), min(len(devices), len(lanes)))
                self.assertEqual(sorted(lane for group in launched.values() for lane in group),
                                 list(range(len(lanes))))
