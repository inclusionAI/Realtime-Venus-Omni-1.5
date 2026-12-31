"""Deterministic frame selection and audio alignment for local videos."""

from __future__ import annotations

import math
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class MediaProtocol:
    sample_fps: float = 1.0
    max_frames: int = 128
    audio_sample_rate: int = 16000
    audio_sampling: str = "official_partition"
    timestamp_sampling: str = "exact_fps"

    def validate(self) -> None:
        if self.sample_fps <= 0:
            raise ValueError("sample_fps must be positive")
        if self.max_frames <= 0:
            raise ValueError("max_frames must be positive")
        if self.audio_sample_rate <= 0:
            raise ValueError("audio_sample_rate must be positive")
        if self.audio_sampling not in {"official_partition", "duration_adaptive_pm1"}:
            raise ValueError("Unknown audio sampling mode")
        if self.timestamp_sampling not in {"exact_fps", "official_minicpmo"}:
            raise ValueError("Unknown frame sampling mode")


@dataclass
class PreparedMedia:
    video_path: Path
    audio_path: Path | None
    timestamps: list[float]
    frames: list[Image.Image]
    audio_segments: list[np.ndarray] | None
    duration_seconds: float

    @property
    def has_audio(self) -> bool:
        return self.audio_segments is not None


def normalize_response(response: Any) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response.strip()
    if isinstance(response, tuple):
        return normalize_response(response[0] if response else "")
    if isinstance(response, dict):
        for key in ("text", "response", "content"):
            if key in response:
                return normalize_response(response[key])
    text = getattr(response, "text", None)
    if text is not None:
        return normalize_response(text)
    return str(response).strip()


def _candidate_timestamps(duration: float, sample_fps: float) -> list[float]:
    candidate_count = max(1, math.ceil(duration * sample_fps))
    return [index / sample_fps for index in range(candidate_count)]


def _official_minicpmo_timestamps(
    duration: float,
    max_frames: int,
) -> list[float]:
    """Match minicpmo-utils' released video sampler.

    Short videos use one main frame at each integer second.  Long videos use
    a 0.1-second candidate grid and uniformly retain ``max_frames`` entries.
    """
    if duration > max_frames:
        candidates = [round(index * 0.1, 1) for index in range(max(1, int(duration / 0.1)))]
    else:
        candidates = [float(index) for index in range(max(1, math.ceil(duration)))]
    return _uniform_cap(candidates, max_frames)


def _uniform_cap(values: list[float], limit: int) -> list[float]:
    if len(values) <= limit:
        return values
    positions = np.linspace(0, len(values) - 1, limit, dtype=np.int64)
    return [values[int(position)] for position in positions]


def _official_audio_partition(
    timestamps: list[float],
    duration: float,
    video_path: Path,
    audio_path: Path | None,
    protocol: MediaProtocol,
) -> list[np.ndarray] | None:
    """Match ``minicpmo.utils.get_video_frame_audio_segments`` exactly.

    The official MiniCPM helper partitions the complete audio track at the
    selected frame timestamps. With a uniform frame cap, gaps between sparse
    frames are therefore retained in the preceding audio segment.
    """
    from minicpmo.utils import get_audio_segments

    return get_audio_segments(
        timestamps=timestamps,
        duration=duration,
        video_path=str(video_path),
        audio_path=str(audio_path) if audio_path is not None else None,
        sr=protocol.audio_sample_rate,
        adjust_length=False,
        use_ffmpeg=False,
    )


def _timestamp_centered_audio_windows(
    timestamps: list[float],
    duration: float,
    video_path: Path,
    audio_path: Path | None,
    protocol: MediaProtocol,
) -> list[np.ndarray] | None:
    """Return real [t-1s, t+1s] audio for each selected long-video frame."""
    from minicpmo.utils import get_audio_segments

    boundaries: list[float] = []
    for timestamp in timestamps:
        boundaries.extend([max(0.0, timestamp - 1.0), min(duration, timestamp + 1.0)])
    partitioned = get_audio_segments(
        timestamps=boundaries,
        duration=duration,
        video_path=str(video_path),
        audio_path=str(audio_path) if audio_path is not None else None,
        sr=protocol.audio_sample_rate,
        adjust_length=False,
        use_ffmpeg=False,
    )
    if partitioned is None:
        return None
    selected = [
        np.asarray(segment, dtype=np.float32) for segment in partitioned[::2][: len(timestamps)]
    ]
    if len(selected) != len(timestamps):
        raise RuntimeError(
            f"unaligned timestamp-centered audio windows: "
            f"timestamps={len(timestamps)} audio={len(selected)} "
            f"path={video_path}"
        )
    return selected


def _ffmpeg_exact_frame_fallback(
    video_path: Path,
    frame_indices: list[int],
    frame_height: int,
    frame_width: int,
) -> np.ndarray:
    """Decode exact source frame indices when decord cannot decode a codec.

    Some valid long VP9/H.264 files trigger decord's threaded decoder EOF or
    ``avcodec_send_packet`` assertions. FFmpeg can decode those same files
    completely. Select the already-computed source frame indices in one
    sequential pass so this fallback changes neither timestamps nor the
    project-wide 1 FPS / uniform-cap policy.
    """
    import imageio_ffmpeg

    if not frame_indices:
        return np.empty((0, frame_height, frame_width, 3), dtype=np.uint8)
    # FFmpeg's expression parser has a depth limit. Balance the addition
    # tree so selecting many exact frames does not exhaust that limit.
    select_terms = [f"eq(n\\,{frame_index})" for frame_index in frame_indices]
    while len(select_terms) > 1:
        select_terms = [
            "(" + "+".join(select_terms[start : start + 2]) + ")"
            for start in range(0, len(select_terms), 2)
        ]
    select_expression = select_terms[0]
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"select={select_expression}",
        "-fps_mode",
        "vfr",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
    )
    bytes_per_frame = frame_height * frame_width * 3
    expected_bytes = len(frame_indices) * bytes_per_frame
    if len(completed.stdout) != expected_bytes:
        raise RuntimeError(
            "ffmpeg exact-frame fallback produced an unexpected byte count: "
            f"path={video_path} expected={expected_bytes} "
            f"actual={len(completed.stdout)} stderr="
            f"{completed.stderr.decode(errors='replace')}"
        )
    return np.frombuffer(completed.stdout, dtype=np.uint8).reshape(
        len(frame_indices),
        frame_height,
        frame_width,
        3,
    )


def prepare_media(
    video_path: str | Path,
    audio_path: str | Path | None,
    protocol: MediaProtocol,
    use_audio: bool,
    *,
    decord_threads: int = 0,
) -> PreparedMedia:
    """Decode frames and aligned audio using the declared media protocol."""
    from decord import VideoReader, cpu
    from decord._ffi.base import DECORDError

    protocol.validate()
    video_path = Path(video_path)
    audio_path = Path(audio_path) if audio_path is not None else None
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    if audio_path is not None and not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=decord_threads)
    total_frames = len(reader)
    source_fps = float(reader.get_avg_fps())
    if total_frames <= 0 or source_fps <= 0:
        raise ValueError(
            f"invalid video metadata: path={video_path} frames={total_frames} fps={source_fps}"
        )
    duration = total_frames / source_fps
    if protocol.timestamp_sampling == "official_minicpmo":
        timestamps = _official_minicpmo_timestamps(
            duration,
            protocol.max_frames,
        )
    else:
        timestamps = _uniform_cap(
            _candidate_timestamps(duration, protocol.sample_fps),
            protocol.max_frames,
        )

    # Extremely low-FPS inputs can map adjacent timestamps to the same frame.
    # Preserve the first timestamp for every unique source frame so audio and
    # visual units remain one-to-one.
    unique_pairs: list[tuple[int, float]] = []
    seen_indices: set[int] = set()
    for timestamp in timestamps:
        frame_index = min(int(timestamp * source_fps), total_frames - 1)
        if frame_index not in seen_indices:
            unique_pairs.append((frame_index, timestamp))
            seen_indices.add(frame_index)
    frame_indices = [pair[0] for pair in unique_pairs]
    timestamps = [pair[1] for pair in unique_pairs]

    decoded_batches: list[np.ndarray] = []
    try:
        for start in range(0, len(frame_indices), 32):
            batch_indices = frame_indices[start : start + 32]
            decoded_batches.append(reader.get_batch(batch_indices).asnumpy())
        decoded_frames = np.concatenate(decoded_batches, axis=0)
    except DECORDError as decord_error:
        shape_reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=decord_threads)
        first_frame = shape_reader[0].asnumpy()
        warnings.warn(
            f"decord failed. Using ffmpeg exact-frame fallback for {video_path}: {decord_error}",
            RuntimeWarning,
        )
        decoded_frames = _ffmpeg_exact_frame_fallback(
            video_path=video_path,
            frame_indices=frame_indices,
            frame_height=int(first_frame.shape[0]),
            frame_width=int(first_frame.shape[1]),
        )

    # The checkpoint processor handles aspect-preserving resizing.
    frames = [Image.fromarray(array).convert("RGB") for array in decoded_frames]
    audio_segments = None
    if use_audio:
        centered = protocol.audio_sampling == "duration_adaptive_pm1" and duration > 256.0
        sampler = _timestamp_centered_audio_windows if centered else _official_audio_partition
        audio_segments = sampler(timestamps, duration, video_path, audio_path, protocol)
        if audio_segments is not None and len(audio_segments) != len(frames):
            raise RuntimeError("Unequal frame and audio segment counts")

    return PreparedMedia(
        video_path=video_path,
        audio_path=audio_path,
        timestamps=timestamps,
        frames=frames,
        audio_segments=audio_segments,
        duration_seconds=duration,
    )
