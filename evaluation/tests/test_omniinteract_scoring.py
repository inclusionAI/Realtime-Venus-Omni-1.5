"""Check pilot and full scoring inputs with the bundled slot builder."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


RUNNER = Path(__file__).resolve().parents[1] / "omni/online/runners/omniinteract"


class OmniInteractScoringTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.run = root / "pilot"
        self.run.mkdir()
        evaluator = RUNNER / "dependencies/native_audio_v2/evaluator"
        with patch.dict(sys.modules), patch.object(sys, "path", [str(RUNNER / "code"), str(evaluator), *sys.path]):
            for name in ("common", "build_slots", "runner", "protocol", "scoring_inputs"):
                sys.modules.pop(name, None)
            import protocol
            protocol.MANIFEST = root / "manifest.json"
            import scoring_inputs
        self.scoring = scoring_inputs
        self.protocol = protocol
        self.rows = []
        for subset, count in protocol.SCENE_COUNTS.items():
            for i in range(count):
                name = f"{subset}/videos__{i:04}"
                self.rows.append(dict(subset=subset, video=f"{subset}/videos/{i:04}.mp4",
                                      output_name=name, sample_id=name, approx_duration=30))
        self.sample = self.rows[64]
        self.bind()
        self.gt = root / "1q1a/annotations/0064.json"
        protocol.save(self.gt, [dict(question_time=1, answer_time=10), dict(question_time=2, answer_time=4)])
        entry = dict(video="videos/0064.mp4", annotation="annotations/0064.json", scene_type="nested")
        protocol.save(root / "1q1a/video_json_map.json", dict(entries=[entry]))

    def bind(self):
        p = self.protocol
        p.save(p.MANIFEST, self.rows)
        p.save(self.run / "inputs.json", [self.sample])
        p.save(self.run / "protocol.json", dict(data_root=str(self.run.parent),
               manifest_sha256=p.digest(p.MANIFEST), samples=[self.sample["output_name"]]))

    def test_pilot_uses_release_map_and_current_annotations(self):
        row, = self.scoring.scoring_rows(self.run)
        self.assertEqual(row["sample_id"], "1q1a__videos__0064")
        self.assertEqual((row["scene"], row["slots"]), ("nested", 2))
        self.assertEqual(row["gt_sha256"], self.protocol.digest(self.gt))
        self.assertEqual(json.loads((self.run / "inputs.json").read_bytes()), [self.sample])
        self.sample["gt_sha256"] = "0" * 64
        self.bind()
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            self.scoring.scoring_rows(self.run)

    def test_full_score_rejects_single_video(self):
        full = self.scoring.inference_dir(self.run.parent)
        self.run.rename(full)
        with self.assertRaisesRegex(ValueError, "fixed manifest"):
            self.scoring.scoring_rows(full)

    def test_pilot_still_requires_the_fixed_manifest(self):
        self.rows.pop()
        self.bind()
        with self.assertRaisesRegex(ValueError, "subset coverage"):
            self.scoring.scoring_rows(self.run)
