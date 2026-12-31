"""Public InteractionBench and Memory preparation without GPUs, judges or network access."""

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ONLINE = ROOT / "omni/online"
IB = runpy.run_path(str(ONLINE / "prepare_interactionbench.py"))
OVB = ONLINE / "memory/omnivideobench/code"
with patch.dict(sys.modules), patch.object(sys, "path", [str(OVB), *sys.path]):
    COHORT = runpy.run_path(str(OVB / "prepare_cohort.py"))
MEDIA = runpy.run_path(str(OVB / "memory_media.py"))


class PublicInteractionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_decoded_pts_use_real_intervals_and_final_duration(self):
        video = self.root / "video.mp4"
        annotation = self.root / "annotation.json"
        video.touch()
        annotation.write_bytes(b"{}")
        frames = [{"best_effort_timestamp_time": t} for t in ("2.01", "2.06", "2.30")]
        frames[-1]["pkt_duration_time"] = "0.04"
        payload = {"frames": frames, "streams": [{"codec_name": "av1"}]}

        def probe():
            with patch.object(subprocess, "check_output", return_value=json.dumps(payload)):
                return IB["probe_media"](video, annotation, "ffprobe")

        meta = probe()
        self.assertEqual(meta["raw_first_start_s"], 2.01)
        self.assertEqual(meta["frame_start_times_s"], [0, .05, .29])
        self.assertEqual(meta["frame_end_times_s"], [.05, .29, .33])
        self.assertFalse(meta["average_FPS_used_for_indexing"])
        frames[-1].pop("pkt_duration_time")
        with self.assertRaisesRegex(ValueError, "duration"):
            probe()
        frames.reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            probe()

    def test_public_catalogs_materialize_without_judge_or_external_runtime(self):
        code = self.root / "codes/interactionbench"
        data = self.root / "sources/interactionbench"
        for rel in ("annotations/demo", "videos/demo", "mcq"):
            (data / rel).mkdir(parents=True)
        # Use the public smoke IDs so the actual catalog validators run unchanged.
        names = ("-6QYAYbS6eU 2N_O3FGwyeo x_TQqlxbMvA U8Qz7K0LP_o yozkwh0XUkQ 8hgNWxPO1ys "
                 "3Ri6y4iyRoE ayZCEywfjoA aWkEJ5_EhtI ULtARtzywBI 3SR7ldOiJcE 4S6K3SqK-4s").split()
        ids = []
        for i, name in enumerate(names + [f"demo{j}" for j in range(800)]):
            items = [dict(question="Which?", time_type="ABC"[i % 3], answers=["held-out"])] * (1 + (i < 248))
            ids.extend(f"{name}#{index}" for index in range(len(items)))
            (data / f"annotations/demo/{name}.json").write_text(json.dumps(dict(items=items, duration_s=1)))
            (data / f"videos/demo/{name}.mp4").write_bytes(b"test")
        for key, rel in IB["SCORE_SOURCES"].items():
            (code / rel).parent.mkdir(parents=True, exist_ok=True)
            (code / rel).write_text("\n".join(ids) if key == "sha256_047" else "fixture")
        options = [json.dumps(dict(item_id=key, options=["first", "second"])) for key in ids[:688]]
        (data / "mcq/mcq_options_v4.jsonl").write_text("\n".join(options))
        (data / "mcq/mcq_key_v4.jsonl").write_text("held-out")
        original = subprocess.check_output

        def local_output(argv, *args, **kwargs):
            if argv[0] == "git":
                return IB["REVISION"] if "HEAD" in argv else ""
            if argv[0] == "ffprobe":
                return json.dumps(dict(streams=[dict(codec_name="av1")], frames=[
                    dict(best_effort_timestamp_time="3", duration_time="1")]))
            return original(argv, *args, **kwargs)

        work = self.root / "work"
        config = self.root / "config.json"
        argv = ["prepare_interactionbench.py", "--benchmark-root", str(self.root),
                "--config", str(config), "--work-directory", str(work)]
        env = dict(REALTIME_VENUS_MODEL_PATH=str(self.root / "model"), PYTHONDONTWRITEBYTECODE="1",
                   VENUS_FFPROBE="ffprobe", INTERACTION_FPS="2")
        with patch.dict(os.environ, env), patch.object(sys, "argv", argv), \
                patch.object(subprocess, "check_output", new=local_output):
            IB["main"]()
        settings = json.loads(config.read_bytes())
        self.assertEqual(settings["model"], str(self.root / "model"))
        for name, window in (("interactionbench", 16), ("memory-interactionbench", 24)):
            binding = "interaction_catalog" if window == 16 else "memory_interaction_catalog"
            payload = Path(settings["bindings"][binding]).read_text()
            self.assertNotIn("held-out", payload)
            catalog = json.loads(payload)
            self.assertEqual((len(catalog["items"]), catalog["visual_fps"], catalog["native_chunk_ms"],
                              catalog["context_max_units"]), (1060, 2, 500, window))
            source = work / name / "source"
            self.assertTrue((source / "code/venus_cache.py").is_file())
            subprocess.run([sys.executable, "-B", source / "code/run.py", "--help"],
                           check=True, stdout=subprocess.DEVNULL)

    def test_memory_cohort_validates_release_and_option_order(self):
        (self.root / "data.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "original flat"):
            COHORT["prepare"](self.root, self.root / "cohort.json")
        row = dict(question="Which?", options=["A. Red", "B) Blue", "Green", "Yellow"],
                   reasoning_steps=[dict(modality="audio", evidence="00:01.5 to 01:03")])
        self.assertEqual(COHORT["evidence_times"](row, "audio"), [[1.5, 63]])
        self.assertTrue(COHORT["question_prompt"](row).endswith("A. Red\nB. Blue\nC. Green\nD. Yellow"))
        row["options"][0] = "B. Red"
        with self.assertRaisesRegex(ValueError, "order"):
            COHORT["question_prompt"](row)

    def test_memory_cohort_prepares_all_lanes_and_both_fixed_subsets(self):
        videos = self.root / "videos"
        videos.mkdir()
        for index in range(628):
            (videos / f"video_{index}.mp4").touch()
        # Exactly 19 s before the end is eligible. A later timestamp in the
        # same evidence step disqualifies the entire question for that modality.
        rows = [
            dict(video=f"videos/video_{i % 628}.mp4", duration="01:00", question="Which?",
                 options=list("ABCD"), correct_option="B", audio_type="speech", question_type="demo",
                 reasoning_steps=[dict(modality=m, evidence="00:41" if i < limit else "00:41 to 00:42")
                                  for m, limit in (("audio", 655), ("vision", 527))])
            for i in range(1000)
        ]
        payload = json.dumps(rows).encode()
        (self.root / "data.json").write_bytes(payload)
        audio = SimpleNamespace(start_time=103, time_base=.01)
        media = SimpleNamespace(start_time=100, duration=6000, streams=SimpleNamespace(video=[1], audio=[audio]))
        av = SimpleNamespace(open=lambda *a, **kw: nullcontext(media), time_base=100)
        output = self.root / "cohort.json"
        prepare = COHORT["prepare"]
        with patch.dict(prepare.__globals__, ANNOTATIONS_SHA256=hashlib.sha256(payload).hexdigest()), \
                patch.dict(sys.modules, av=av), patch("builtins.print"):
            prepare(self.root, output)
        cohort = json.loads(output.read_bytes())
        self.assertEqual(cohort["smoke"], ["video_17"])
        self.assertEqual(cohort["score_subsets"], dict(early_audio=list(range(655)), early_visual=list(range(527))))
        self.assertAlmostEqual(cohort["entries"]["video_17"]["audio_offset"], .03)
        self.assertEqual(len(cohort["assignments"]), 16)
        self.assertCountEqual([name for lane in cohort["assignments"] for name in lane], cohort["entries"].keys())
        config = self.root / "config.json"
        config.write_text(json.dumps(dict(work_directory="work", bindings=dict(memory_ovb_cohort=output.name))))
        source = Path(subprocess.check_output([
            sys.executable, "-B", ROOT / "online_eval.py", "prepare",
            "--config", config, "--bench", "memory/omnivideobench",
        ], text=True).strip())
        self.assertEqual(json.loads((source / "RUN_CONFIG.json").read_bytes())["cohort"], str(output))
        for helper in ("memory_media", "venus_cache", "duplex_history"):
            self.assertTrue((source / f"code/{helper}.py").is_file())
        subprocess.run([sys.executable, "-B", source / "code/run_logits.py", "--help"],
                       check=True, stdout=subprocess.DEVNULL)

    def test_memory_video_never_returns_a_future_frame(self):
        path = self.root / "video_17.mp4"
        path.touch()
        stream = SimpleNamespace(codec_context=SimpleNamespace())
        timestamps = [100, 145, 151, 190]
        media = SimpleNamespace(start_time=100, streams=SimpleNamespace(video=[stream]))

        def frame(pts):
            return SimpleNamespace(pts=pts, time_base=.01,
                                   to_image=lambda: SimpleNamespace(convert=lambda _: pts))

        media.decode = lambda _: map(frame, timestamps)
        av = SimpleNamespace(open=lambda *a, **kw: nullcontext(media), time_base=100)
        with patch.dict(sys.modules, av=av):
            self.assertEqual(list(MEDIA["iter_frames_before"](path, [0, .5, 1])), [100, 145, 190])
            timestamps.pop(0)
            with self.assertRaisesRegex(ValueError, "at/before"):
                list(MEDIA["iter_frames_before"](path, [0, .5, 1]))
