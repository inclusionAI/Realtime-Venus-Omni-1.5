"""Regression tests for paired FDB v1.5 inference and single-model scoring."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


RUNNER = Path(__file__).resolve().parents[2] / "audio/online/runners/fdb_v1.5"


def load(module):
    spec = importlib.util.spec_from_file_location(module, RUNNER / f"{module}.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


with patch.object(sys, "path", [str(RUNNER), *sys.path]):
    import fdb_split
    launch = load("launch")
    score = load("score")
speech = load("speech")


class FDBTest(unittest.TestCase):
    def test_cropped_inputs_and_matching_predictions_cannot_pass_as_full(self):
        self.assertEqual({t: n for t, (n, _) in fdb_split.RELEASE.items()}, {
            "user_interruption": 200, "user_backchannel": 98,
            "talking_to_other": 100, "background_speech": 100,
        })
        base = Path(self.enterContext(TemporaryDirectory()))
        data, output = base / "data", base / "full"
        for task in score.TARGET:
            src, dst = data / task / "1", output / task / task / "1"
            src.mkdir(parents=True)
            dst.mkdir(parents=True)
            for name in ("input.json", "clean_input.json", "metadata.json"):
                (src / name).write_text("{}")
            for prefix in ("", "clean_"):
                inp, out = src / f"{prefix}input.wav", dst / f"{prefix}output.wav"
                inp.write_bytes(inp.name.encode())
                out.write_bytes(out.name.encode())
                row = dict(task=task, sample_id="1", input_path=str(inp.relative_to(data)),
                           audio_output_path=str(out.relative_to(output / task)),
                           settings={"input_sha256": hashlib.sha256(inp.read_bytes()).hexdigest()},
                           audio_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
                (output / task / f"{prefix}predictions.jsonl").write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "Incomplete full split"):
            score.pairs(data, output, False)

        # A miniature pinned release exercises the success path without shipping audio.
        digest = hashlib.sha256(b"".join(hashlib.sha256(n).digest()
                                         for n in (b"input.wav", b"clean_input.wav"))).hexdigest()
        with patch.dict(fdb_split.RELEASE, {task: (1, digest) for task in score.TARGET}):
            self.assertEqual(len(score.pairs(data, output, False)), 4)
            task = "user_backchannel"
            src = data / task / "1"
            src.rename(src.with_name("2"))
            with self.assertRaisesRegex(ValueError, "missing IDs.*unexpected"):
                score.pairs(data, output, False)
            src.with_name("2").rename(src)
            (src / "input.wav").write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "audio mismatch"):
                score.pairs(data, output, False)
            (src / "input.wav").write_bytes(b"input.wav")
            for name in ("predictions.jsonl", "clean_predictions.jsonl"):
                (output / task / name).write_text("")
            with self.assertRaisesRegex(ValueError, "Missing pair"):
                score.pairs(data, output, False)

    def test_preflight_stops_full_run_but_keeps_smoke_and_filtered_replays(self):
        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        (base / "user_interruption/1").mkdir(parents=True)
        self.enterContext(patch.object(launch, "DATA", base))
        self.enterContext(patch.object(launch, "REFERENCE_AUDIO", Path(__file__)))
        child = self.enterContext(patch.object(launch.subprocess, "run"))
        args = ["--output-dir", str(base / "results"), "--server-url", "ws://localhost"]
        with patch.object(sys, "argv", ["launch.py", "run", *args]), \
                patch.object(sys, "stderr", io.StringIO()) as err, self.assertRaises(SystemExit) as exc:
            launch.main()
        self.assertNotEqual(exc.exception.code, 0)
        self.assertIn("Incomplete full split", err.getvalue())
        child.assert_not_called()
        for flags, split in [(["smoke"], "smoke"), (["run", "--limit", "1"], "partial"),
                             (["run", "--sample-ids", "1"], "partial")]:
            with patch.object(sys, "argv", ["launch.py", *flags, *args, "--task", "user_interruption"]):
                launch.main()
            self.assertEqual(Path(child.call_args.args[0][-1]), base / "results" / split / "user_interruption")

    def test_invalid_rescore_does_not_erase_report(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "smoke/scores.json"
            path.parent.mkdir()
            path.write_text("{}")
            with patch("sys.argv", ["score", "--smoke", "--output-dir", tmp, "--data-root", tmp,
                                    "--config", str(Path(tmp) / "missing.json")]):
                with self.assertRaisesRegex(ValueError, "one pair"):
                    score.main()
            self.assertEqual(path.read_text(), "{}")

    def test_pairing_and_split_boundaries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "smoke"
            data = Path(tmp) / "data"
            task = "user_interruption"
            source = data / task / "1"
            folder = root / task
            source.mkdir(parents=True)
            (folder / task / "1").mkdir(parents=True)
            for name in ("input.json", "clean_input.json", "metadata.json"):
                (source / name).write_text("{}")
            for prefix in ("", "clean_"):
                inp = source / f"{prefix}input.wav"
                out = folder / task / "1" / f"{prefix}output.wav"
                inp.write_bytes(inp.name.encode())
                out.write_bytes(out.name.encode())
                row = {"task": task, "sample_id": "1", "input_path": str(inp.relative_to(data)),
                       "audio_output_path": str(out.relative_to(folder)),
                       "audio_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                       "settings": {"input_sha256": hashlib.sha256(inp.read_bytes()).hexdigest(),
                                    "length_penalty": 0.8}}
                manifest = folder / f"{prefix}predictions.jsonl"
                manifest.write_text(json.dumps(row))
            self.assertEqual(score.pairs(data, root, True), [(task, source, folder / task / "1")])
            (data / task / "2").mkdir()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                score.pairs(data, root, False)
            row["settings"]["length_penalty"] = 0.9
            manifest.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                score.pairs(data, root, True)
            out.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                score.pairs(data, root, True)

    def test_timing_and_single_model_summary(self):
        segments = [dict(start=a * 16000, end=b * 16000) for a, b in [(0, 1), (1.5, 2), (4, 5)]]
        observed = speech.timing(segments, [0.5, 3])
        self.assertEqual(observed["stop_latency_s"], 1.5)
        self.assertEqual(observed["response_latency_s"], 1)
        rows = [{"timing": observed, "behaviour": "C_RESPOND"},
                {"timing": speech.timing([], [0.5, 3]), "behaviour": "C_UNKNOWN"}]
        result = score.summarize("user_interruption", rows)
        self.assertEqual(result["rates"][result["target_behaviour"]], 0.5)
        self.assertEqual(result["stop_latency_s"], {"n": 1, "mean": 1.5, "median": 1.5})
        self.assertEqual(score.summarize("user_backchannel", rows)["target_behaviour"], "C_RESUME")

    def test_no_invalid_or_truncated_judgments(self):
        choice = SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="{}"))
        reply = SimpleNamespace(id="test", choices=[choice], model="test")
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: reply)))
        args = client, {"model": "test"}, "rubric", "transcript"
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            score.judge(*args, json.loads, attempts=1)
        choice.finish_reason = "stop"
        choice.message.content = '{"behaviour": ["unknown"]}'
        with self.assertRaisesRegex(ValueError, "behaviour"):
            score.judge(*args, json.loads, attempts=1)

    def test_retry_uses_the_same_judge_request(self):
        choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"behaviour":["C_RESPOND"]}'))
        replies = [SimpleNamespace(id="failed", choices=[]),
                   SimpleNamespace(id="ok", choices=[choice], model="test")]
        create = Mock(side_effect=replies)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch.object(score, "sleep"):
            result = score.judge(client, {"model": "test", "request_options": {"temperature": 0}},
                                 "rubric", "transcript", json.loads)
        self.assertEqual(result["receipt_id"], "ok")
        self.assertEqual(create.call_args_list[0], create.call_args_list[1])
        self.assertEqual(create.call_args.kwargs["temperature"], 0)


if __name__ == "__main__":
    unittest.main()
