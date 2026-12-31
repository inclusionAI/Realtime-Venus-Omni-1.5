"""Generate the 250-video OmniInteract inference manifest from the public release."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import subprocess

from protocol import SCENE_COUNTS


def collect(dataset, ffprobe):
    videos = []
    for subset, count in SCENE_COUNTS.items():
        root = dataset / subset
        if subset == "1qna":
            paths = [p.relative_to(root) for p in sorted((root / "videos_bench").glob("*/*.mp4"))]
            annotations = [Path("annotations") / p.relative_to("videos_bench").with_suffix(".json") for p in paths]
        else:
            entries = json.loads((root / "video_json_map.json").read_bytes())["entries"]
            if any(item.get("scene_type") not in {"multi_turn", "nested"} for item in entries):
                raise ValueError(f"Invalid or missing scene_type for {subset}")
            paths = [Path(item["video"]) for item in entries]
            annotations = [Path(item["annotation"]) for item in entries]
        if len(paths) != count or len(set(paths)) != count or len(set(annotations)) != count:
            raise ValueError(f"Expected {count} unique videos and annotations for {subset}")
        for path, annotation in zip(paths, annotations, strict=True):
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", path.stem):
                raise ValueError(f"Invalid OmniInteract video ID for {path}")
            for asset in (path, annotation):
                if asset.is_absolute() or ".." in asset.parts or not (root / asset).is_file():
                    raise ValueError(f"Missing or invalid OmniInteract input {subset}/{asset}")
            videos.append((subset, path))
    labels = {f"{subset}/videos__{path.stem}" for subset, path in videos}
    if len(labels) != len(videos) or "1q1a/videos__0064" not in labels:
        raise ValueError("Duplicate OmniInteract sample IDs or missing pilot video 0064")

    def describe(item):
        subset, path = item
        duration_text = subprocess.check_output([
            ffprobe, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(dataset / subset / path),
        ], text=True)
        duration = float(duration_text)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid duration for {subset}/{path}")
        label = f"{subset}/videos__{path.stem}"
        return dict(subset=subset, sample_id=label, output_name=label,
                    video=(Path(subset) / path).as_posix(), approx_duration=duration)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(describe, videos))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffprobe", default=os.getenv("VENUS_FFPROBE", "ffprobe"))
    args = parser.parse_args()
    try:
        rows = collect(args.dataset.resolve(), args.ffprobe)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Prepared {len(rows)} OmniInteract videos at {args.output}")


if __name__ == "__main__":
    main()
