"""Decode the original audio and choose one released midpoint frame per block."""
import json
import math
import subprocess
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from protocol import FRAME_EDGE, INPUT_RATE, count_steps, locked, read, save

cv2.setNumThreads(1)


def cache(source, scratch, output_name, step_ms):
    source = Path(source)
    dest = scratch / "media" / output_name / str(step_ms)
    ready = dest / "ready.json"
    stat = source.stat()
    identity = dict(source=str(source), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    with locked(dest / ".lock"):
        if ready.is_file():
            meta = read(ready)
            if meta["identity"] == identity and (dest / "frames.npy").is_file() and (dest / "audio.s16").is_file():
                return dest, meta
            ready.unlink()

        ffprobe = os.getenv("VENUS_FFPROBE", "ffprobe")
        cmd = [ffprobe, "-v", "error", "-show_entries",
               "format=duration,start_time:stream=codec_type,start_time", "-of", "json", str(source)]
        info = json.loads(subprocess.check_output(cmd))
        duration = float(info["format"]["duration"])
        origin = float(info["format"].get("start_time", 0))
        audio_stream = next(s for s in info["streams"] if s["codec_type"] == "audio")
        if round((float(audio_stream.get("start_time", origin)) - origin) * INPUT_RATE) != 0:
            raise ValueError(f"Unexpected audio offset in {source}")

        cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries",
               "frame=best_effort_timestamp_time", "-of", "json", str(source)]
        pts = [float(f["best_effort_timestamp_time"]) - origin
               for f in json.loads(subprocess.check_output(cmd))["frames"]]
        cap = cv2.VideoCapture(str(source))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.
            width, height = (int(cap.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
            scale = FRAME_EDGE / math.sqrt(width * height)
            resized = (max(1, round(width * scale)), max(1, round(height * scale)))
            selected = []
            for i in range(count_steps(duration, step_ms)):
                index = int((i + .5) * step_ms / 1000 * fps)
                end = min(duration, (i + 1) * step_ms / 1000)
                selected.append(index if index < len(pts) and pts[index] <= end + 1e-6 else -1)
            indices = sorted(set(selected) - {-1})
            positions = {index: i for i, index in enumerate(indices)}
            frames = np.lib.format.open_memmap(
                dest / "frames.npy", mode="w+", dtype=np.uint8,
                shape=(len(indices), resized[1], resized[0], 3),
            )
            for index in range(indices[-1] + 1 if indices else 0):
                if not cap.grab():
                    raise ValueError(f"Video decode failure {source}, frame {index}")
                if index in positions:
                    ok, decoded = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Frame {index} is unavailable in {source}")
                    image = Image.fromarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))
                    frames[positions[index]] = np.asarray(image.resize(resized, Image.Resampling.BICUBIC))
            frames.flush()
        finally:
            cap.release()

        args = [os.getenv("VENUS_FFMPEG", "ffmpeg"), "-nostdin", "-v", "error", "-threads", "1", "-i", str(source),
                "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(INPUT_RATE), "-f", "s16le", "pipe:1"]
        with (dest / "audio.s16").open("wb") as handle:
            subprocess.run(args, stdout=handle, check=True)
        if not (dest / "audio.s16").stat().st_size:
            raise ValueError(f"No audio decoded from {source}")
        meta = dict(identity=identity, duration=duration, fps=fps, size=list(resized), frame_indices=indices,
                    frame_pts=[pts[i] for i in indices], plan=[positions.get(i, -1) for i in selected])
        save(ready, meta)
        return dest, meta
