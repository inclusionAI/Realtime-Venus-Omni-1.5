"""Prefix selection and prompt loading shared by the two temporal evaluations."""

import ast
import math
import subprocess
from pathlib import Path


def template(path: Path, name: str) -> str:
    """Read a public benchmark's prompt as data without importing its runners."""
    code = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in code.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            return node.value.value
    raise ValueError(f"Missing string constant {name} in {path}")


def interval(start: float, end: float, window: str) -> tuple[float, float]:
    """Shorten an already legal interval. Never extend it into earlier footage."""
    if window not in ("official", "recent16"):
        raise ValueError(f"Unknown context window: {window}")
    if not 0 <= start < end or not math.isfinite(end):
        raise ValueError(f"Invalid prefix [{start}, {end})")
    return (max(start, end - 16) if window == "recent16" else start), end


def cut(source: Path, output: Path, start: float, end: float, *, lossless=False) -> Path:
    """Re-encode the requested interval inside a private per-sample scratch space."""
    if not source.is_file():
        raise FileNotFoundError(source)
    if not 0 <= start < end:
        raise ValueError(f"Invalid clip [{start}, {end})")
    args = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.6f}",
        "-i",
        str(source),
        "-t",
        f"{end - start:.6f}",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
    ]
    if lossless:
        args.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-preset",
                "ultrafast",
                "-crf",
                "0",
                "-threads",
                "2",
            ]
        )
    subprocess.run([*args, str(output)], check=True, timeout=240)
    return output


def ovo_prefix(source: Path, scratch: Path, window: str) -> Path:
    if window == "official":
        return source

    from decord import VideoReader, cpu

    reader = VideoReader(str(source), ctx=cpu(0), num_threads=1)
    timestamps = reader.get_frame_timestamp([0, len(reader) - 1])
    duration = float(timestamps[-1][1] - timestamps[0][0])
    del reader
    start, end = interval(0, duration, window)
    if start == 0:
        return source
    return cut(source, scratch / f"{source.stem}-tail.mp4", start, end, lossless=True)
