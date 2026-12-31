#!/usr/bin/env python3
"""Deterministic audio-video media preparation for the evaluation project.

Three spatial policies are intentionally distinct:

``square_resize``
    Force every decoded frame to ``frame_size x frame_size``.
``aspect_area_resize``
    Preserve aspect ratio while resizing to approximately
    ``frame_size ** 2`` pixels.  This is used by Qwen-family processors.
``model_native_aspect``
    Pass the source-resolution frame to MiniCPM-o and let its checkpoint
    processor preserve aspect ratio while applying ``scale_resolution=448``.

Benchmark-specific runners construct prompts and retain the official scoring
logic; this module owns the shared sampling and spatial protocol.
"""

from __future__ import annotations

import math
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


@dataclass(frozen=True)
class MediaProtocol:
    sample_fps: float = 2.0
    frame_size: int = 448
    max_frames: int = 300
    audio_sample_rate: int = 16000
    audio_sampling: str = "fixed_window"
    timestamp_sampling: str = "exact_fps"
    spatial_preprocess: str = "square_resize"

    def validate(self) -> None:
        if self.sample_fps != 2.0:
            raise ValueError("InteractionBench uses 2 FPS and 500 ms units")
        if self.frame_size <= 0:
            raise ValueError("frame_size must be positive")
        if self.max_frames <= 0:
            raise ValueError("max_frames must be positive")
        if self.audio_sample_rate <= 0:
            raise ValueError("audio_sample_rate must be positive")
        if self.audio_sampling not in {
            "fixed_window",
            "official_partition",
            "duration_adaptive_pm1",
        }:
            raise ValueError(
                "audio_sampling must be fixed_window, official_partition, "
                "or duration_adaptive_pm1"
            )
        if self.timestamp_sampling != "exact_fps":
            raise ValueError("InteractionBench uses exact_fps timestamps")
        if self.spatial_preprocess not in {
            "square_resize",
            "aspect_area_resize",
            "model_native_aspect",
        }:
            raise ValueError(
                "spatial_preprocess must be square_resize, "
                "aspect_area_resize, or model_native_aspect"
            )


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


def _uniform_cap(values: list[float], limit: int) -> list[float]:
    if len(values) <= limit:
        return values
    positions = np.linspace(0, len(values) - 1, limit, dtype=np.int64)
    return [values[int(position)] for position in positions]


def aspect_preserving_area_size(
    original_size: tuple[int, int],
    scale_resolution: int,
) -> tuple[int, int]:
    """Return an aspect-preserving size near ``scale_resolution ** 2``.

    The downstream model processor may make a small additional adjustment to
    satisfy its patch-factor divisibility requirement.  Keeping this helper
    model-agnostic avoids silently imposing either MiniCPM's 14-pixel or
    Qwen's 28-pixel grid on another checkpoint.
    """
    width, height = original_size
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size: {original_size}")
    scale = scale_resolution / math.sqrt(width * height)
    return (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )


def _fixed_audio_windows(
    timestamps: list[float],
    duration: float,
    video_path: Path,
    audio_path: Path | None,
    protocol: MediaProtocol,
) -> list[np.ndarray] | None:
    """Load one fixed-duration audio window for each selected video frame.

    ``minicpmo.utils.get_audio_segments`` normally partitions all audio
    between consecutive frame timestamps. After uniformly capping a long
    video, consecutive selected timestamps can be several seconds apart; the
    default behavior would therefore keep the *entire* audio track and break
    the 300-unit cap. Interleave each selected timestamp with its fixed window
    end, then discard the gap segments returned by the official helper.
    """
    from minicpmo.utils import get_audio_segments

    window_seconds = 1.0 / protocol.sample_fps
    boundaries: list[float] = []
    for timestamp in timestamps:
        boundaries.extend(
            [timestamp, min(timestamp + window_seconds, duration)]
        )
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

    selected = partitioned[::2][: len(timestamps)]
    target_samples = max(
        1,
        int(round(protocol.audio_sample_rate * window_seconds)),
    )
    normalized: list[np.ndarray] = []
    for segment in selected:
        value = np.asarray(segment, dtype=np.float32)
        if len(value) < target_samples:
            value = np.pad(value, (0, target_samples - len(value)))
        elif len(value) > target_samples:
            value = value[:target_samples]
        normalized.append(value)
    if len(normalized) != len(timestamps):
        raise RuntimeError(
            f"unaligned fixed audio windows: timestamps={len(timestamps)} "
            f"audio={len(normalized)} path={video_path}"
        )
    return normalized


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
        boundaries.extend(
            [max(0.0, timestamp - 1.0), min(duration, timestamp + 1.0)]
        )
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
        np.asarray(segment, dtype=np.float32)
        for segment in partitioned[::2][: len(timestamps)]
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
    sequential pass to preserve the timestamps and frame selection.
    """
    import imageio_ffmpeg

    if not frame_indices:
        return np.empty((0, frame_height, frame_width, 3), dtype=np.uint8)
    terms = [f"eq(n\\,{frame_index})" for frame_index in frame_indices]
    while len(terms) > 1:
        terms = ["(" + terms[i] + "+" + terms[i+1] + ")" if i+1 < len(terms) else terms[i] for i in range(0,len(terms),2)]
    select_expression = terms[0]
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-threads", "1", "-filter_threads", "1",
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
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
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
) -> PreparedMedia:
    """Decode frames and aligned audio using the declared media protocol."""
    # The online runners use only the resize helper and decode with FFmpeg.
    from decord import VideoReader, cpu
    from decord._ffi.base import DECORDError

    protocol.validate()
    video_path = Path(video_path)
    audio_path = Path(audio_path) if audio_path is not None else None
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    if audio_path is not None and not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    reader = VideoReader(str(video_path), ctx=cpu(0))
    total_frames = len(reader)
    source_fps = float(reader.get_avg_fps())
    if total_frames <= 0 or source_fps <= 0:
        raise ValueError(
            f"invalid video metadata: path={video_path} "
            f"frames={total_frames} fps={source_fps}"
        )
    duration = total_frames / source_fps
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
        shape_reader = VideoReader(str(video_path), ctx=cpu(0))
        first_frame = shape_reader[0].asnumpy()
        warnings.warn(
            "decord failed; using ffmpeg exact-frame fallback for "
            f"{video_path}: {decord_error}",
            RuntimeWarning,
        )
        decoded_frames = _ffmpeg_exact_frame_fallback(
            video_path=video_path,
            frame_indices=frame_indices,
            frame_height=int(first_frame.shape[0]),
            frame_width=int(first_frame.shape[1]),
        )

    frames: list[Image.Image] = []
    for array in decoded_frames:
        frame = Image.fromarray(array.astype("uint8")).convert("RGB")
        if protocol.spatial_preprocess == "model_native_aspect":
            frames.append(frame)
        elif protocol.spatial_preprocess == "aspect_area_resize":
            frames.append(
                frame.resize(
                    aspect_preserving_area_size(
                        frame.size,
                        protocol.frame_size,
                    ),
                    resample=Image.Resampling.BICUBIC,
                )
            )
        else:
            frames.append(
                frame.resize(
                    (protocol.frame_size, protocol.frame_size),
                    resample=Image.Resampling.BICUBIC,
                )
            )

    audio_segments: list[np.ndarray] | None = None
    if use_audio:
        if protocol.audio_sampling == "official_partition":
            audio_segments = _official_audio_partition(
                timestamps=timestamps,
                duration=duration,
                video_path=video_path,
                audio_path=audio_path,
                protocol=protocol,
            )
        elif protocol.audio_sampling == "duration_adaptive_pm1":
            if duration <= 256.0:
                audio_segments = _official_audio_partition(
                    timestamps=timestamps,
                    duration=duration,
                    video_path=video_path,
                    audio_path=audio_path,
                    protocol=protocol,
                )
            else:
                audio_segments = _timestamp_centered_audio_windows(
                    timestamps=timestamps,
                    duration=duration,
                    video_path=video_path,
                    audio_path=audio_path,
                    protocol=protocol,
                )
        else:
            audio_segments = _fixed_audio_windows(
                timestamps=timestamps,
                duration=duration,
                video_path=video_path,
                audio_path=audio_path,
                protocol=protocol,
            )
        if audio_segments is not None:
            if len(audio_segments) != len(frames):
                raise RuntimeError(
                    f"unaligned A/V units: frames={len(frames)} "
                    f"audio={len(audio_segments)} path={video_path}"
                )

    return PreparedMedia(
        video_path=video_path,
        audio_path=audio_path,
        timestamps=timestamps,
        frames=frames,
        audio_segments=audio_segments,
        duration_seconds=duration,
    )


class MiniCPMO45AVEngine:
    """One-GPU MiniCPM-o 4.5 engine with optional last-video media cache."""

    def __init__(
        self,
        model_path: str | Path,
        adapter_path: str | Path | None = None,
        protocol: MediaProtocol | None = None,
        max_input_tokens: int = 40960,
        max_new_tokens: int = 32,
        cache_last_media: bool = True,
        audio_chunk_length: float | None = None,
    ) -> None:
        # Keep MiniCPM-specific Transformers imports out of the shared media
        # preparation path. Other adapters can reuse MediaProtocol and
        # prepare_media but must load their own Transformers model classes.
        from adapters.minicpmo45_lora import load_minicpmo45

        self.model_path = Path(model_path)
        self.adapter_path = Path(adapter_path) if adapter_path is not None else None
        self.protocol = protocol or MediaProtocol()
        self.protocol.validate()
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.cache_last_media = cache_last_media
        self._cache_key: tuple[str, str | None, bool] | None = None
        self._cache_value: PreparedMedia | None = None

        self.model, self.adapter_runtime = load_minicpmo45(
            self.model_path,
            self.adapter_path,
            init_audio=True,
            audio_chunk_length=audio_chunk_length,
        )

    def get_media(
        self,
        video_path: str | Path,
        audio_path: str | Path | None = None,
        use_audio: bool = True,
    ) -> PreparedMedia:
        key = (
            str(Path(video_path).resolve()),
            str(Path(audio_path).resolve()) if audio_path is not None else None,
            use_audio,
        )
        if self.cache_last_media and key == self._cache_key:
            assert self._cache_value is not None
            return self._cache_value
        value = prepare_media(video_path, audio_path, self.protocol, use_audio)
        if self.cache_last_media:
            self._cache_key = key
            self._cache_value = value
        return value

    @torch.inference_mode()
    def generate(
        self,
        video_path: str | Path,
        prompt: str,
        audio_path: str | Path | None = None,
        use_audio: bool = True,
    ) -> str:
        media = self.get_media(video_path, audio_path, use_audio)
        contents: list[Any] = []
        if media.audio_segments is None:
            contents.extend(media.frames)
        else:
            for frame, audio in zip(media.frames, media.audio_segments):
                contents.extend([frame, audio])
        contents.append(prompt)

        user_message = {"role": "user", "content": contents}
        if media.audio_segments is None:
            messages = [user_message]
        else:
            system_message = self.model.get_sys_prompt(
                mode="omni",
                language="en",
            )
            messages = [system_message, user_message]

        response = self.model.chat(
            msgs=messages,
            max_new_tokens=self.max_new_tokens,
            max_inp_length=self.max_input_tokens,
            do_sample=False,
            use_image_id=False,
            max_slice_nums=1,
            use_tts_template=False,
            enable_thinking=False,
            omni_mode=media.audio_segments is not None,
            generate_audio=False,
            # Each audio array is paired with one selected frame.  The
            # MiniCPM-o default merges every audio array from the same chat
            # message before embedding, which destroys this interleaving and
            # leaves most audio placeholders unfilled.
            merge_audio_from_same_content=False,
        )
        return normalize_response(response)
