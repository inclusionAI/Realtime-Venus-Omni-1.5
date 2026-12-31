"""Exercise OmniInteract's aligned scoring path with a short interrupted Talker WAV."""
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave


RUNNER = Path(__file__).resolve().parents[1] / "omni/online/runners/omniinteract"
CODE = RUNNER / "code"
SCORER = RUNNER / "dependencies/native_audio_v2"


def write_wav(path, pcm):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        output.writeframes(pcm)


def read_wav(path, **kwargs):
    # Stand in for soundfile using the actual PCM bytes so the aligner input is testable.
    with wave.open(path, "rb") as source:
        return memoryview(source.readframes(source.getnframes())).cast("h"), source.getframerate()


class OmniInteractPlaybackTest(unittest.TestCase):
    def test_talker_identity_cannot_change_the_protocol(self):
        import runpy
        protocol = runpy.run_path(str(CODE / "protocol.py"))
        spec = protocol["PROTOCOL"]
        matches = protocol["matches_protocol"]
        self.assertTrue(matches(spec))
        self.assertTrue(matches(dict(spec, talker=dict(spec["talker"], kind="talker"))))
        self.assertFalse(matches(dict(spec, talker=dict(spec["talker"], kind="text"))))
        self.assertFalse(matches(dict(spec, talker=dict(spec["talker"], speech_tokens_per_unit=10))))
        self.assertFalse(matches(dict(spec, output_rate=16000)))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        src = root / "full/inference/sample"
        raw = src / "alignment_input"
        # Talker generates two words. Playback starts 500 ms late and stops after one.
        first, second = b"\x01\x00" * 12000, b"\x02\x00" * 12000
        write_wav(raw / "output.wav", first + second)
        write_wav(src / "output.wav", bytes(24000) + first)
        (raw / "wav_transcript.json").write_text(json.dumps({
            "chunks": [{"turn": 1, "text": "hello world", "timestamp": [0, 1]}],
        }))
        (src / "playout.json").write_text(json.dumps({
            "sample_rate": 24000,
            "spans": [{"turn": 1, "raw_start": 0, "play_start": 12000, "samples": 12000}],
        }))
        (root / "full/protocol.json").write_text(json.dumps({"data_root": str(root)}))
        (root / "annotation.json").write_text("{}")

        aligner = Mock()
        aligner.align.return_value = [[
            SimpleNamespace(text="hello", start_time=0.1, end_time=0.35),
            SimpleNamespace(text="world", start_time=0.6, end_time=0.9),
        ]]
        modules = {
            "torch": Mock(), "venus_model.asr": Mock(),
            "soundfile": SimpleNamespace(read=read_wav),
            "numpy": SimpleNamespace(asarray=lambda x, dtype: x, float32=float),
            "check": Mock(), "runner": Mock(),
        }
        env = dict(D=str(root), L=str(root), X=str(root), P=str(root), F=str(CODE))
        with patch.dict(sys.modules, modules), patch.dict(os.environ, env), \
                patch.object(sys, "path", [str(CODE), str(SCORER), *sys.path]), \
                patch.object(sys, "argv", ["observe.py", "aligned", "0", "1"]), patch("builtins.print"):
            sys.modules.pop("audio", None)  # The repository also has a top-level audio package.
            score = runpy.run_path(str(SCORER / "run_eval.py"))
            sha = score["sha"]
            wav_hash = sha(src / "output.wav")
            (src / ".done").write_text(json.dumps({"wav_sha256": wav_hash}))
            modules["check"].source.return_value = {"wav": wav_hash, "events": "trace"}
            row = dict(sample_id="one", output_name="sample", scene="1q1a", slots=1,
                       annotation="annotation.json", gt_sha256=sha(root / "annotation.json"))
            observe = runpy.run_path(str(CODE / "observe.py"))
            observe["run_one"](row, aligner)

        self.validate = score["validated_input"]
        self.options = SimpleNamespace(input_mode="aligned", timing_dir=root / "bounded/aligned")
        self.item = score["read"](self.options.timing_dir / "one/item.json")
        self.aligner = aligner
        self.generated = first + second

    def test_aligns_generated_wave_and_scores_only_played_words(self):
        self.aligner.align.assert_called_once()
        call = self.aligner.align.call_args.kwargs
        self.assertEqual(call["text"], ["hello world"])
        [(samples, rate)] = call["audio"]
        self.assertEqual((samples.tobytes(), rate), (self.generated, 24000))
        _, _, chunks = self.validate(self.item, self.options)
        self.assertEqual([chunk["text"] for chunk in chunks], ["hello"])
        self.assertEqual(chunks[0]["timestamp"], [0.6, 0.85])
        self.assertEqual(chunks[0]["aligned_words"], [{"text": "hello", "start": 0.6, "end": 0.85}])

    def test_rejects_other_modes_or_changed_playback_evidence(self):
        with self.assertRaises(ValueError):
            self.validate(dict(self.item, mode="asr"), self.options)
        for field in ("wav", "playout_json", "model_json"):
            with self.subTest(field=field):
                path = Path(self.item[field])
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                try:
                    with self.assertRaises(ValueError):
                        self.validate(self.item, self.options)
                finally:
                    path.write_bytes(original)
