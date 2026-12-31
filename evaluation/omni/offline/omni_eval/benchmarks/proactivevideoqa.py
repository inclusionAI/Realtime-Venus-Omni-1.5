"""Independent, timestamped audiovisual windows for ProactiveVideoQA."""

import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from . import judge

# Seconds per window, frames per second
PRESETS = {"WEB": (2, 2), "EGO": (5, 1), "TV": (5, 1), "VAD": (5, 1)}


def samples(root: Path, options: dict, window: str):
    for subset in options.get("subsets", PRESETS):
        if subset not in PRESETS:
            raise ValueError(f"Unknown ProactiveVideoQA subset: {subset}")
        folder = root / subset
        for item in json.loads((folder / "anno.json").read_text(encoding="utf-8")):
            yield {
                "id": f"{subset}:{item['question_id']}",
                "subset": subset,
                "video": str(folder / "videos" / item["video"]),
                "duration": float(item["duration"]),
                "conversation": item["conversation"],
                "answer": item["answer"],
            }


def _windows(item):
    seconds, fps = PRESETS[item["subset"]]
    duration = item["duration"]
    cutoff = float(item["answer"][-1]["reply_timespan"][1])
    for start in range(0, int(duration), seconds):
        if start > cutoff:
            break
        yield start, min(duration, start + seconds), fps


def _prompts(turns, start, end):
    question = turns[0]["content"]
    context = "".join(t["content"] + "\n" for t in turns if start < float(t["time"]) <= end)
    prefix = context + "\n" if context else ""
    # Preserve the published subtitle prompt's spelling and blank line.
    source = "video and subtites" if context else "video"
    gate = (
        f"{prefix}Is the following question answerable by the {source}? "
        f"Only reply with yes or no.\n{question}"
    )
    return gate, prefix + question


def _indices(pts, start, end, fps):
    import numpy as np

    tolerance = max(1e-6, end * np.finfo(np.float32).eps)
    first, stop = np.searchsorted(pts, np.array([start, end]) - tolerance)
    if stop <= first:
        raise ValueError(f"No frames in [{start}, {end})")
    targets = start + np.arange(math.ceil((end - start) * fps - 1e-8)) / fps
    return np.searchsorted(pts, targets - tolerance).clip(first, stop - 1).tolist()


class _Video:
    def __init__(self, path):
        import decord
        import numpy as np

        self.reader = decord.VideoReader(path, ctx=decord.cpu(0), num_threads=1)
        self.pts = self.reader.get_frame_timestamp(list(range(len(self.reader))))[:, 0].astype(
            float
        )
        if not np.isfinite(self.pts).all() or np.any(np.diff(self.pts) < 0):
            raise ValueError("Invalid video frame timestamps")
        info = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=start_time:stream=codec_type",
                    "-of",
                    "json",
                    path,
                ]
            )
        )
        if abs(float(info["format"]["start_time"])) > 1 / self.reader.get_avg_fps() + 0.001:
            raise ValueError("Nonzero origin: check stream synchronization")
        self.audio = None
        if any(s["codec_type"] == "audio" for s in info["streams"]):
            pcm = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    path,
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-af",
                    "aresample=async=1:first_pts=0",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "f32le",
                    "pipe:1",
                ]
            )
            if not pcm:
                raise ValueError("Empty audio stream")
            self.audio = np.frombuffer(pcm, dtype="<f4")

    def inputs(self, start, end, fps):
        import numpy as np
        from PIL import Image

        indices = _indices(self.pts, start, end, fps)
        frames = self.reader.get_batch(indices).asnumpy()
        content = []
        # One audio segment per second, following all frames from that second.
        for offset in range(0, len(frames), fps):
            for array in frames[offset : offset + fps]:
                frame = Image.fromarray(array).convert("RGB")
                ratio = 448 / math.sqrt(frame.width * frame.height)
                size = tuple(max(1, round(x * ratio)) for x in frame.size)
                content.append(frame.resize(size, Image.Resampling.BICUBIC))
            if self.audio is not None:
                t = start + offset // fps
                left, right = t * 16000, round(min(t + 1, end) * 16000)
                audio = self.audio[left:right]
                content.append(np.pad(audio, (0, right - left - len(audio))))
        return content, self.pts[indices].tolist()


def _chat(model, content, prompt, audio):
    import torch

    with torch.inference_mode():
        result = model.model.chat(
            msgs=[{"role": "user", "content": [*content, prompt]}],
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            temperature=0,
            max_new_tokens=256,
            max_slice_nums=1,
            use_image_id=False,
            omni_mode=audio,
            generate_audio=False,
            return_prompt=True,
        )
    # With return_prompt=True, merged checkpoints append an optional waveform.
    if not isinstance(result, tuple) or len(result) not in (2, 3):
        raise TypeError("Expected (text, prompt) or (text, prompt, audio)")
    text = result[0]
    if not isinstance(text, str):
        raise TypeError("Expected a text response")
    return text


def predict(sample: dict, model, scratch: Path, options: dict, window: str) -> dict:
    if float(getattr(model.model.config, "audio_chunk_length", 1)) != 1:
        raise ValueError("ProactiveVideoQA requires one-second audio chunks")
    video = _Video(sample["video"])
    results = []
    for start, end, fps in _windows(sample):
        media, pts = video.inputs(start, end, fps)
        gate, question = _prompts(sample["conversation"], start, end)
        raw = _chat(model, media, gate, video.audio is not None)
        reply = (
            _chat(model, media, question, video.audio is not None) if "yes" in raw.lower() else None
        )
        results.append(
            {
                "start": start,
                "time": end,
                "frame_times": pts,
                "audio": video.audio is not None,
                "gate": raw,
                "response": reply,
            }
        )
    if not results:
        raise ValueError(f"No windows for {sample['id']}")
    return {
        "subset": sample["subset"],
        "question": sample["conversation"][0]["content"],
        "answer": sample["answer"],
        "windows": results,
    }


def _pauc(turn, scores):
    """Step-function PAUC, omega=0.5, starting at 0.5 on the [0, 2] scale."""
    start, end = map(float, turn["reply_timespan"])
    if end <= start:
        raise ValueError("Invalid reference reply span")
    cutoff = float(turn["related_timespan"][1])
    # Sum the contribution of each score change over its remaining duration.
    value, current, last_related = 0.25, 0.5, 0
    for time, rating in sorted(scores):
        level = rating - 1
        if time <= cutoff:
            last_related = level
        elif level < last_related:
            continue
        remaining = 1 - 0.5 * (time - start) / (end - start)
        value += (level - current) * remaining / 2
        current = level
    return value


def score(rows: list[dict], options: dict, window: str) -> dict:
    ratings = judge.load(options.get("judgments"))
    turns = defaultdict(list)
    for row in rows:
        for turn, requests in judge.turns(row):
            points = []
            for request in requests:
                key = request["id"]
                if key not in ratings:
                    raise ValueError(f"Missing judgment for {key}. See docs/proactive.md.")
                points.append((request["time"], ratings[key]))
            turns[row["subset"]].append(_pauc(turn, points))
    if not turns:
        raise ValueError("No reference answers")
    parts = {k: fmean(v) * 100 for k, v in turns.items()}
    return {
        "score": fmean(parts.values()),
        "subtasks": parts,
        "turns": {k: len(v) for k, v in turns.items()},
        "metric": "PAUC",
    }
