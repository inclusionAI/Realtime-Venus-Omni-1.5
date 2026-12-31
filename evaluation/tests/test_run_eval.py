"""Exercise the dispatch contract without launching inference or external judges."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_eval as launcher
from online_eval import registered_profiles


class LauncherTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.cfg = self.root / "config.json"
        self.commands = []

    def invoke(self, *args, **env):
        def record(cmd, *, check, env):
            path = Path(cmd[cmd.index("--config") + 1]) if "--config" in cmd else None
            cfg = json.loads(path.read_bytes()) if path else {}
            self.commands.append((cmd, env, path, cfg))

        with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", ["run_eval", *args]), \
                patch.object(subprocess, "run", side_effect=record), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return launcher.main()

    def test_suite_coverage_and_dry_run(self):
        expected = registered_profiles()
        for mode in ("audio", "omni"):
            names = {k for k, (path, _) in expected.items() if path.parent.name == mode}
            self.assertEqual(set(launcher.SUITES[mode + "-online"].values()), names)
        self.assertEqual(set(launcher.SUITES["audio-offline"].values()), set(launcher.TASKS))
        cfg = json.loads((launcher.OMNI / "config.example.json").read_bytes())
        self.assertEqual(set(launcher.SUITES["omni-offline"].values()), set(cfg["benchmarks"]))
        result = self.invoke("--suite", "all", "--dry-run", "--output-dir", str(self.root / "unused"))
        self.assertEqual(result, 0)
        self.assertEqual(self.commands, [])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_each_benchmark_from_parent_directory(self):
        (self.root / "evaluation").symlink_to(launcher.ROOT, target_is_directory=True)
        env = {"PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
        for suite, names in launcher.SUITES.items():
            for name, native in names.items():
                with self.subTest(suite=suite, bench=name):
                    result = subprocess.run(
                        ["bash", "evaluation/run_eval.sh", "--suite", suite, "--bench", name,
                         "--stage", "infer", "--dry-run"],
                        cwd=self.root, env=env, capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    commands = [s for s in result.stdout.splitlines() if s.startswith("+ ")]
                    self.assertEqual(len(commands), 1)
                    self.assertIn(f"--bench {native}", commands[0])

    def test_only_requested_suite_and_profile(self):
        cfg = {"model": "base", "bindings": {"model": "old"},
               "benchmarks": {"openmmi": {"bindings": {"model": "older", "catalog": "../data"}}}}
        self.cfg.write_text(json.dumps(cfg))
        rc = self.invoke("--suite", "omni-online", "--bench", "omnimmi", "openmmi", "--config",
                         str(self.cfg), REALTIME_VENUS_MODEL_PATH=str(self.root))
        self.assertEqual(rc, 0)
        self.assertEqual([cmd[2] for cmd, *_ in self.commands], ["run", "score"])
        for cmd, _, path, effective in self.commands:
            self.assertEqual(cmd[-2:], ["--bench", "openmmi"])
            self.assertEqual(path.parent, self.root)
            self.assertFalse(path.exists())
            self.assertEqual(effective["benchmarks"]["openmmi"]["bindings"],
                             {"model": str(self.root), "catalog": "../data"})
        self.assertEqual(json.loads(self.cfg.read_bytes()), cfg)

    def test_both_windows_with_requested_workers(self):
        self.invoke("--suite", "omni-offline", "--bench", "ovobench", "streamingbench", "--window", "both",
                    "--gpus", "2,5", "--stage", "infer")
        self.assertEqual(len(self.commands), 2)
        for cmd, env, *_ in self.commands:
            self.assertIn("--nproc-per-node=2", cmd)
            self.assertEqual(cmd[-2:], ["--window", "both"])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2,5")

    def test_judge_uses_same_subset_and_never_runs_for_score_only(self):
        args = ("--suite", "omni-offline", "--bench", "proactivevideoqa", "--limit", "2",
                "--output-dir", str(self.root))
        env = dict(MOONSHOT_API_KEY="moonshot-fixture")
        self.invoke(*args, **env)
        self.assertEqual(len(self.commands), 5)
        collect, judge, score = self.commands[-3:]
        self.assertIn("collect", collect[0])
        self.assertEqual(collect[0][-2:], ["--limit", "2"])
        folder = self.root / "proactivevideoqa/official/first-2"
        self.assertIn(str(folder / "predictions.jsonl"), judge[0])
        self.assertEqual(judge[0][-1], str(folder / "ratings.jsonl"))
        self.assertNotIn("moonshot-fixture", " ".join(judge[0]))
        self.assertNotIn("--temperature", judge[0])
        self.assertEqual(score[-1]["benchmarks"]["proactivevideoqa"]["options"]["judgments"], judge[0][-1])
        self.commands.clear()
        self.invoke(*args, "--stage", "score", **env)
        self.assertEqual(len(self.commands), 1)
        self.assertIn("score", self.commands[0][0])

    def test_openai_credentials_do_not_trigger_kimi_grading(self):
        self.invoke("--suite", "omni-offline", "--bench", "proactivevideoqa",
                    JUDGE_MODEL="test", OPENAI_API_KEY="test", OPENAI_BASE_URL="test")
        self.assertFalse(any("omni_eval.benchmarks.judge" in cmd for cmd, *_ in self.commands))

    def test_invalid_selections_do_not_launch(self):
        for args in (["--bench", "omnimmi"], ["--bench", "all", "dailyomni"],
                     ["--gpus", "1,1"], ["--bench", "dailyomni", "--window", "recent16"]):
            with self.assertRaises(SystemExit):
                self.invoke("--suite", "omni-offline", *args)
        for stage in ("score", "score-smoke"):
            with self.assertRaises(SystemExit):
                self.invoke("--suite", "omni-online", "--bench", "pa-delegate", "--stage", stage)
        self.assertEqual(self.commands, [])

    def test_online_device_boundaries_and_external_scoring(self):
        args = ("--suite", "omni-online", "--stage", "infer", "--bench")
        self.assertEqual(self.invoke(*args, "omnivideobench-memory", "--gpus", "0"), 0)
        self.assertEqual(self.commands.pop()[1]["CUDA_VISIBLE_DEVICES"], "0")
        self.invoke(*args, "interactionbench-memory", CUDA_VISIBLE_DEVICES="2,4")
        self.assertEqual(self.commands[0][1]["INTERACTION_MEMORY_CARDS"], "2,4")
        self.commands.clear()
        self.cfg.write_text("{}")
        rc = self.invoke("--suite", "audio-online", "--bench", "fdb-v1.5", "--stage", "all", "--config", str(self.cfg))
        self.assertEqual(rc, 0)
        self.assertEqual([cmd[2] for cmd, *_ in self.commands], ["run", "score"])

    def test_smoke_scoring_is_explicit_and_does_not_launch_full_scoring(self):
        for suite, bench in (("audio-online", "fdb-v1.5"), ("audio-online", "fdb-v3"),
                             ("omni-online", "omnilife-speech"), ("omni-online", "interactionbench-memory")):
            self.commands.clear()
            self.assertEqual(self.invoke("--suite", suite, "--bench", bench, "--stage", "score-smoke"), 0)
            self.assertEqual(len(self.commands), 1)
            cmd = self.commands[0][0]
            self.assertEqual(cmd[2], "score")
            self.assertEqual(cmd[-2:], ["--", "--smoke"])
        self.invoke("--suite", "omni-online", "--bench", "interactionbench", "--stage", "smoke", "--limit", "2")
        self.assertEqual(self.commands[-1][0][-3:], ["--", "--limit", "2"])

    def test_suite_default_does_not_start_optional_asr(self):
        self.assertEqual(self.invoke("--suite", "audio-online"), 0)
        self.assertEqual([(cmd[2], cmd[-1]) for cmd, *_ in self.commands],
                         [("run", "audio/fdb_v1.5"), ("run", "fdbv3"), ("score", "fdbv3")])

    def test_suite_default_finishes_with_manual_scoring_instructions(self):
        self.cfg.write_text("{}")
        for suite in ("audio-online", "audio-offline"):
            self.commands.clear()
            self.assertEqual(self.invoke("--suite", suite, "--config", str(self.cfg)), 0)
            self.assertTrue(self.commands)
        self.assertNotEqual(self.invoke("--suite", "audio-offline", "--bench", "mmau-pro",
                                        "--stage", "score", "--config", str(self.cfg)), 0)

    def test_single_and_batch_use_the_same_config(self):
        for filename in ("dailyomni", "mmau", "omni-offline", "audio-offline", "online", "fdb-v3"):
            (self.root / f"{filename}.json").write_text("{}")
        with patch.dict(os.environ, REALTIME_VENUS_EVAL_CONFIG_DIR=str(self.root)):
            args = launcher.parse(["--suite", "all"])
            tasks = {}
            for suite in launcher.SUITES:
                for cfg, jobs in launcher.plan(args, suite):
                    for name in jobs if isinstance(jobs, list) else [jobs]:
                        tasks[name] = cfg
            self.assertEqual(len(tasks), 23)
            self.assertNotIn("pa-delegate", tasks)
            for suite, names in launcher.SUITES.items():
                for key, native in names.items():
                    if native not in tasks:
                        continue
                    shell = launcher.parse(["--suite", suite, "--bench", key])
                    script = launcher.parse([], suite=suite, bench=key)
                    self.assertEqual(list(launcher.plan(script, suite)), list(launcher.plan(shell, suite)))
                    self.assertEqual(shell.stage, script.stage)
                    self.assertEqual(tasks[native], launcher.task_config(shell, suite, native))
            self.assertEqual(tasks["daily_omni"], self.root / "dailyomni.json")
            self.assertEqual(tasks["mmau_test"], self.root / "mmau.json")
            self.assertEqual(tasks["fdbv3"], self.root / "fdb-v3.json")
            self.assertEqual(tasks["memory/interactionbench"], self.root / "online.json")
