"""Smoke scoring must check its own inputs and leave the complete split untouched."""

import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1] / "omni/online"
IB = runpy.run_path(str(ROOT / "runners/interactionbench/code/interaction_smoke.py"))
OVB = runpy.run_path(str(ROOT / "memory/omnivideobench/code/score_logits.py"))
VIS = runpy.run_path(str(ROOT / "runners/vispeak/code/smoke_sample.py"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class InteractionSmokeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.items = [dict(item_id=kind, time_type=kind, units=[None] * 28) for kind in "ABC"]

    def test_selection_uses_only_public_task_information(self):
        self.items.append(dict(item_id="short", time_type="A", units=[None] * 20))
        self.assertEqual(IB["smoke_ids"](self.items, 1), ["A"])
        self.assertEqual(IB["smoke_ids"](self.items, 2), ["A", "B"])
        self.assertEqual(IB["smoke_ids"](self.items, 3), ["short", "B", "C"])
        with self.assertRaises(ValueError):
            IB["smoke_ids"](self.items, 0)

    def test_both_interaction_profiles_require_exact_smoke_coverage(self):
        spec = dict(role="example", checkpoint_sha256="checkpoint")
        for memory, ids in [(False, ["A"]), (True, ["A", "B"])]:
            directory = self.root / str(memory)
            write(directory / "COMPLETE.json", dict(items=len(ids), item_ids=ids,
                  checkpoint_sha256=spec["checkpoint_sha256"], native_protocol="native"))
            for item_id in ids:
                row = dict(item_id=item_id, model=spec["role"], complete=True, protocol="native",
                           GT_not_in_inference_input=True, session_reset=dict(visual_fps=2),
                           n_polls=28, history=[None] * 28)
                if memory:
                    row["memory_stats"] = {}
                path = directory / (hashlib.sha256(item_id.encode()).hexdigest() + ".json")
                write(path, row)
            def verify():
                return IB["verify_predictions"](directory, {"items": self.items}, spec, memory=memory)
            self.assertEqual([row["item_id"] for row in verify()], ids)
            extra = directory / "unexpected.json"
            write(extra, {})
            with self.assertRaises(ValueError):
                verify()
            extra.unlink()
            write(path, dict(row, complete=False))
            with self.assertRaises(ValueError):
                verify()
            path.unlink()
            with self.assertRaises(ValueError):
                verify()

    def test_omnivideo_scores_only_verified_smoke_and_rejects_partial_full_run(self):
        entry = dict(seconds=14, qa=[dict(id="q", gold="B")])
        cohort = dict(entries=dict(video_0=entry, video_1=entry), smoke=["video_0"], score_subsets={})
        raw = dict(video="video_0", duration=14, predictions=[
            dict(id="q", gold="B", restricted="B", logits=[0.0, 2.0, 0.0, 1.0])])
        logits = self.root / "logits"
        write(logits / "video_0.json", raw)
        write(self.root / "smoke/video_0.json", raw)
        write(self.root / "SMOKE_VERIFIED.json", dict(video="video_0"))
        report = OVB["smoke_summary"](cohort, logits)
        self.assertEqual((report["scope"], report["overall"]["correct"]), ("smoke", 1))
        with self.assertRaises(ValueError):
            OVB["summarize"](cohort, logits)
        write(logits / "video_0.json", dict(raw, duration=16))
        with self.assertRaises(ValueError):
            OVB["smoke_summary"](cohort, logits)

    def test_vispeak_uses_exact_smoke_task_and_index(self):
        directory = self.root / "smoke"
        path = directory / "run/Gesture_Understanding/0000.json"
        write(self.root / "full/run/Gesture_Understanding/0000.json", {})
        with self.assertRaises(ValueError):
            VIS["prediction"](directory, "run")
        write(path, {})
        self.assertEqual(VIS["prediction"](directory, "run")[2], path)
        write(path.with_name("0001.json"), {})
        with self.assertRaises(ValueError):
            VIS["prediction"](directory, "run")


if __name__ == "__main__":
    unittest.main()
