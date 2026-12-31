"""Decode the original OmniVideoBench audio and VFR video for Memory inference."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Iterable, Iterator


SAMPLE_RATE = 16000


def safe_media(path):
    path = Path(path)
    if not path.is_absolute() or not re.fullmatch(r"video_\d+\.mp4", path.name):
        raise ValueError(f"Expected a local OmniVideoBench video file: {path}")
    actual = path.resolve(strict=True)
    if actual.parent != path.parent.resolve() or not actual.is_file():
        raise ValueError(f"Media escaped its directory: {path}")
    return actual


def decode_audio(path: str | Path, end_seconds: float):
    """Decode continuous real mono audio only through the requested source time.

    A shorter real audio track is reported rather than padded with invented
    samples.  All decoding output remains in RAM; no local-disk media cache.
    """
    import numpy as np
    media = safe_media(path)
    if not math.isfinite(end_seconds) or not 0 < end_seconds <= 3600:
        raise ValueError('Audio cutoff must be in (0, 3600] seconds')
    cutoff = format(end_seconds, '.9f')
    argv = [os.getenv('VENUS_FFMPEG', 'ffmpeg'), '-nostdin', '-v', 'error', '-threads', '1',
            '-i', str(media), '-t', cutoff, '-vn',
            '-af', 'atrim=end=' + cutoff + ',aresample=16000', '-ac', '1',
            '-ar', str(SAMPLE_RATE), '-f', 'f32le', 'pipe:1']
    output = subprocess.run(argv, shell=False, check=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=max(180, int(end_seconds * 2)))
    if not output.stdout or len(output.stdout) % 4:
        raise ValueError('Audio decoder returned missing or malformed PCM')
    samples = np.frombuffer(output.stdout, dtype='<f4').copy()
    maximum = math.floor(end_seconds * SAMPLE_RATE + 1e-7)
    samples = samples[:maximum]
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError('Audio decoder returned empty or non-finite samples')
    return samples


EPSILON = 1e-9


def validated_targets(values: Iterable[float]) -> list[float]:
    result = [float(x) for x in values]
    if not result or any(not math.isfinite(x) or x < 0 for x in result):
        raise ValueError('Video targets must be finite nonnegative source times')
    if any(b <= a for a, b in zip(result, result[1:])):
        raise ValueError('Video targets must be strictly increasing')
    return result


def iter_frames_before(path, requested_times: Iterable[float], *, threads: int = 2) -> Iterator[Any]:
    """Decode sequentially, retaining at most current/next decoded video frames.

    Timestamps are relative to the container's source-time origin.  A positive
    first video PTS with no preceding frame is rejected rather than selecting a
    future frame or silently shifting the requested sample grid.  Decoder
    lookahead does not enter the model: only the selected image is returned.
    """
    import av
    media = safe_media(path)
    targets = validated_targets(requested_times)
    if threads not in (1, 2, 4):
        raise ValueError('Use a bounded decoder thread count')
    with av.open(str(media), mode='r') as container:
        if not container.streams.video:
            raise ValueError('Source has no real video stream')
        stream = container.streams.video[0]
        stream.codec_context.thread_count = threads
        stream.codec_context.thread_type = 'FRAME'
        origin = float(container.start_time / av.time_base) if container.start_time is not None else 0.0
        decoded = iter(container.decode(stream))
        index = -1
        last_pts = -math.inf

        def advance():
            nonlocal index, last_pts
            try:
                frame = next(decoded)
            except StopIteration:
                return None
            index += 1
            if frame.pts is None or frame.time_base is None:
                raise ValueError('Decoded video frame lacks a real PTS/time base')
            absolute = float(frame.pts * frame.time_base)
            relative = absolute - origin
            if not math.isfinite(relative) or relative + EPSILON < last_pts:
                raise ValueError('Decoder did not return presentation-ordered real timestamps')
            last_pts = relative
            return frame, relative, absolute, index

        upcoming = advance()
        latest = None
        for target in targets:
            while upcoming is not None and upcoming[1] <= target + EPSILON:
                latest = upcoming
                upcoming = advance()
            if latest is None:
                raise ValueError('No source video frame exists at/before target ' + str(target))
            frame, relative, absolute, source_index = latest
            if relative > target + EPSILON:
                raise AssertionError('A future video frame reached model preprocessing')
            yield frame.to_image().convert('RGB')
