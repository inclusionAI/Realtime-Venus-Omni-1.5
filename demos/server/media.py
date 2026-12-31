"""Convert live and prerecorded media to the upstream 500 ms unit grid."""

import base64
import io
import math
import subprocess
import shutil

import numpy as np
import soundfile as sf
from PIL import Image
from scipy.signal import resample_poly

UNIT = 8000
RATE = 16000
LIMIT = 600


def image_from_bytes(data):
    if not data:
        return None
    with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
        if image.width * image.height > 12_000_000:
            raise ValueError("Camera image too large")
        return image.convert("RGB")


def camera_frame(value):
    if not isinstance(value, str) or len(value) > 1500000 or not value:
        raise ValueError("Invalid camera frame")
    jpeg = base64.b64decode(value, validate=True)
    image_from_bytes(jpeg)
    return jpeg


class LiveAudio:
    """Resample continuous audio with overlap on both sides of every 500 ms cut."""

    def __init__(self, rate):
        if type(rate) is not int or not 8000 <= rate <= 192000 or rate % 2:
            raise ValueError("Invalid audio rate")
        self.rate = rate
        self.size = rate // 2
        divisor = math.gcd(rate, RATE)
        self.up, self.down = RATE // divisor, rate // divisor
        self.guard = (
            math.ceil(10 * max(self.up, self.down) / self.up) + 2 if rate != RATE else 0
        )
        self.buffer = np.empty(0, dtype=np.float32)
        self.start = 0

    def append(self, fmt, encoded):
        if not isinstance(encoded, str) or len(encoded) > 180000:
            raise ValueError("Invalid audio packet")
        if fmt not in ("pcm16", "f32le"):
            raise ValueError("Expected PCM16 or float32")
        raw = base64.b64decode(encoded, validate=True)
        samples = np.frombuffer(raw, "<f4" if fmt == "f32le" else "<i2")
        if fmt == "pcm16":
            samples = samples.astype(np.float32) / 32768
        if not np.all(np.isfinite(samples)):
            raise ValueError("Non-finite PCM values")
        self.buffer = np.concatenate([self.buffer, samples])
        while len(self.buffer) >= self.start + self.size + self.guard:
            wave = (
                resample_poly(self.buffer, self.up, self.down)
                if self.rate != RATE
                else self.buffer
            )
            offset = self.start * RATE // self.rate
            yield np.ascontiguousarray(wave[offset : offset + UNIT])
            self.start += self.size
            if self.start >= 2 * self.size:
                self.buffer = self.buffer[self.size :]
                self.start -= self.size


def _ffmpeg(path, options, container):
    # Force the probed container and disable network access. Never follow playlists.
    binary = shutil.which("ffmpeg")
    if not binary:
        from imageio_ffmpeg import get_ffmpeg_exe
        binary = get_ffmpeg_exe()
    command = [
        binary,
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-f",
        container,
        "-i",
        str(path),
        "-t",
        str(LIMIT + 1),
        *options,
    ]
    try:
        return subprocess.run(
            command, check=True, capture_output=True, timeout=150
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Cannot decode media / 文件无法解码") from exc


def read_file(path, video):
    """Match common.read_media including ffmpeg frame selection and f32 audio."""
    import av

    if not video:
        try:
            with sf.SoundFile(path) as audio:
                if not 1 <= audio.channels <= 8 or not 8000 <= audio.samplerate <= 192000:
                    raise ValueError("Unsupported sample rate or channel count")
                if not 0 < len(audio) <= LIMIT * audio.samplerate:
                    raise ValueError("Audio must be 0–600 s / 音频时长需在 10 分钟内")
                rate = audio.samplerate
                # Keep at most one multichannel block in memory during downmix.
                samples = np.empty(len(audio), dtype=np.float32)
                offset = 0
                for block in audio.blocks(blocksize=65536, dtype="float32", always_2d=True):
                    samples[offset:offset + len(block)] = block.mean(axis=1)
                    offset += len(block)
                if offset != len(samples):
                    raise ValueError("Incomplete audio file")
            if rate != RATE:
                import soxr

                # librosa 0.11 defaults to soxr_hq and rounds the target length up.
                target = math.ceil(len(samples) * RATE / rate)
                samples = soxr.resample(samples, rate, RATE, quality="HQ")
                if len(samples) < target:
                    samples = np.pad(samples, (0, target - len(samples)))
                samples = samples[:target]
            if not np.isfinite(samples).all():
                raise ValueError("Invalid audio values")
            return np.ascontiguousarray(samples), []
        except (sf.LibsndfileError, sf.SoundFileRuntimeError):
            pass

    with (
        path.open("rb") as f,
        av.open(f, options={"protocol_whitelist": "pipe"}) as media,
    ):
        container = media.format.name.split(",")[0]
        if container not in {
            "mov",
            "matroska",
            "avi",
            "mp3",
            "flac",
            "wav",
            "ogg",
            "aac",
            "asf",
            "aiff",
            "mpeg",
            "mpegts",
            "flv",
            "caf",
            "ac3",
        }:
            raise ValueError("Unsupported container")
        if media.duration and media.duration / av.time_base > LIMIT:
            raise ValueError("File exceeds 10 minutes / 文件请控制在 10 分钟以内")
        if video and not media.streams.video:
            raise ValueError("No video track / 未找到视频轨道")
        if not media.streams.audio:
            raise ValueError("A spoken question is required / 请上传含有语音的视频")
        if video:
            track = media.streams.video[0]
            if track.width * track.height > 12_000_000:
                raise ValueError("Video frame too large")

    frames = []
    if video:
        _ffmpeg(
            path,
            [
                "-map",
                "0:v:0",
                "-vf",
                "fps=2:start_time=0",
                str(path.parent / "%08d.jpg"),
            ],
            container,
        )
        frames = sorted(path.parent.glob("*.jpg"))
        if not frames or len(frames) > 2 * LIMIT:
            raise ValueError("Expected 1–1200 video frames")
    raw = _ffmpeg(
        path,
        ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
        container,
    )
    wave = np.frombuffer(raw, dtype="<f4")
    if not 0 < len(wave) <= LIMIT * RATE or not np.all(np.isfinite(wave)):
        raise ValueError("Empty, invalid or oversized audio")
    return wave, frames


def file_unit(wave, frames, index):
    audio = wave[index * UNIT : (index + 1) * UNIT]
    if len(audio) < UNIT:
        audio = np.pad(audio, (0, UNIT - len(audio)))
    image = frames[min(index, len(frames) - 1)] if frames else None
    if image is not None and not isinstance(image, bytes):
        image = image.read_bytes()
    return audio, image
