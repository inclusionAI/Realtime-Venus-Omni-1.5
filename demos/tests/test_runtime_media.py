"""CPU checks for the live media grid."""

import base64
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from demos.server.media import UNIT, LiveAudio, camera_frame, file_unit, read_file
from PIL import Image
from scipy.signal import resample_poly


def encode(data):
    return base64.b64encode(data).decode("ascii")


class MediaTests(unittest.TestCase):
    def test_multichannel_downmix_across_file_blocks(self):
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audio.wav"
            data = np.random.default_rng(5).uniform(-1, 1, (65539, 3)).astype("float32")
            sf.write(path, data, 16000, subtype="FLOAT")
            samples, frames = read_file(path, False)
            self.assertEqual(frames, [])
            np.testing.assert_array_equal(samples, data.mean(axis=1))
            sf.write(path, data[:100], 384000, subtype="FLOAT")
            with self.assertRaises(ValueError):
                read_file(path, False)

    def test_fragmented_pcm16_keeps_partial_unit(self):
        source = np.arange(2 * UNIT, dtype="<i2")
        audio = LiveAudio(16000)
        parts = [
            list(audio.append("pcm16", encode(p.tobytes())))
            for p in np.split(source, [UNIT - 1, UNIT + 1])
        ]
        self.assertEqual([len(p) for p in parts], [0, 1, 1])
        np.testing.assert_array_equal(
            np.concatenate(parts[1] + parts[2]), source / 32768
        )

    def test_resampling_matches_continuous_signal_across_cuts(self):
        audio = LiveAudio(44100)
        samples = (
            np.random.default_rng(17).standard_normal(3 * 22050 + 100).astype("<f4")
        )
        units = [
            unit
            for part in np.array_split(samples, 13)
            for unit in audio.append("f32le", encode(part.tobytes()))
        ]
        self.assertEqual([len(u) for u in units], [UNIT] * 3)
        np.testing.assert_allclose(
            np.concatenate(units),
            resample_poly(samples, 160, 441)[: 3 * UNIT],
            atol=1e-6,
        )

    def test_invalid_inputs_are_rejected_before_buffering(self):
        with self.assertRaises(ValueError):
            LiveAudio(16001)
        audio = LiveAudio(16000)
        for fmt, data in [
            ("f32le", np.array([np.nan], "<f4").tobytes()),
            ("pcm16", b"x"),
            ("wav", b""),
        ]:
            with self.assertRaises(ValueError):
                list(audio.append(fmt, encode(data)))
        self.assertEqual(len(audio.buffer), 0)

    def test_camera_only_accepts_base64_jpeg(self):
        image = Image.new("RGB", (8, 8))
        jpeg, png = io.BytesIO(), io.BytesIO()
        image.save(jpeg, "JPEG")
        image.save(png, "PNG")
        self.assertEqual(camera_frame(encode(jpeg.getvalue())), jpeg.getvalue())
        for invalid in ("", "%", None, "a" * 1500001, encode(png.getvalue())):
            with self.assertRaises((ValueError, OSError)):
                camera_frame(invalid)

    def test_file_tail_zero_pads_and_reuses_last_frame(self):
        frame = SimpleNamespace(read_bytes=lambda: b"last")
        source = np.ones(UNIT + 3, dtype=np.float32)
        tail, image = file_unit(source, [frame], 1)
        self.assertEqual(image, b"last")
        self.assertEqual(tail.shape, (UNIT,))
        np.testing.assert_array_equal(tail[:3], source[-3:])
        self.assertFalse(tail[3:].any())
        silence, image = file_unit(source, [], 2)
        self.assertIsNone(image)
        self.assertFalse(silence.any())
