"""Build the two InteractionBench catalogs using the public release and decoded frame timestamps."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


EVAL = Path(__file__).resolve().parents[2]
UPSTREAM = "Espere-1119-Song/InteractionBench"
REVISION = "f1bf0a44410e5c76f277019549b5365403c492da"
SCORE_SOURCES = {
    "sha256_047": "benchmark/splits/all1060.txt",
    "sha256_059": "interactionbench/metrics.py",
    "sha256_060": "interactionbench/evaluate.py",
    "sha256_061": "interactionbench/data.py",
    "sha256_062": "interactionbench/mcq.py",
    "sha256_063": "interactionbench/judges/base.py",
    "sha256_064": "interactionbench/judges/api.py",
}
PROFILES = {
    "interactionbench": "dependencies/runner",
    "memory/interactionbench": "code/runner",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def probe_media(video, annotation, program):
    stat = video.stat()
    identity = dict(path=str(video), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                    annotation_sha256=sha256(annotation))
    payload = subprocess.check_output([
        program, "-v", "error", "-select_streams", "v:0",
        "-show_frames", "-show_streams",
        "-show_entries", "frame=best_effort_timestamp_time,duration_time,pkt_duration_time:stream=codec_name",
        "-of", "json", str(video),
    ], env=dict(os.environ, LD_LIBRARY_PATH=""))
    probe = json.loads(payload)
    frames = probe["frames"]
    raw = [Decimal(frame["best_effort_timestamp_time"]) for frame in frames]
    if not raw or any(a > b for a, b in zip(raw, raw[1:])):
        raise ValueError(f"Expected decoded presentation timestamps in order for {video}")
    durations = [frames[-1].get(key) for key in ("duration_time", "pkt_duration_time")]
    end = next((Decimal(value) for value in durations if value not in (None, "N/A")
                and Decimal(value) > 0), None)
    if end is None:
        raise ValueError(f"ffprobe could not determine the last video frame duration for {video}")
    origin = raw[0]
    starts = [float(timestamp - origin) for timestamp in raw]
    eof = float(raw[-1] - origin + end)
    ends = starts[1:] + [eof]
    out = video.stat()
    if (out.st_size, out.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise ValueError(f"Video changed while preparing {video}")
    return dict(identity=identity, frame_start_times_s=starts, frame_end_times_s=ends,
                frame_count=len(starts), normalized_source_EOF_s=eof, raw_first_start_s=float(origin),
                codec=probe["streams"][0]["codec_name"], backend="ffprobe_decoded_frames",
                verified=True, average_FPS_used_for_indexing=False)


def catalog_inputs(data, pts, ffprobe, jobs):
    annotations = sorted((data / "annotations").glob("*/*.json"))
    if len(annotations) != 812:
        raise ValueError("Expected 812 public InteractionBench video annotations")

    def prepare(annotation):
        info = json.loads(annotation.read_bytes())
        domain = info.get("domain") or info.get("category") or annotation.parent.name
        video_id = info.get("video_id") or annotation.stem
        if any(not isinstance(x, str) or Path(x).name != x or x in {"", ".", ".."}
               for x in (domain, video_id)):
            raise ValueError(f"Invalid video identity in {annotation}")
        video = data / "videos" / domain / (video_id + ".mp4")
        result = pts / "videos" / domain / (video_id + ".json")
        write_json(result, probe_media(video, annotation, ffprobe))

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for _ in pool.map(prepare, annotations):
            pass


def prepare(benchmark_root, model, config, work, ffprobe, jobs):
    code = benchmark_root / "codes/interactionbench"
    data = benchmark_root / "sources/interactionbench"
    head = subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output([
        "git", "-C", str(code), "status", "--porcelain", "--untracked-files=no",
    ], text=True).strip()
    if head != REVISION or status:
        raise ValueError(f"Use a clean checkout of InteractionBench at {REVISION}")
    if config.exists():
        raise FileExistsError(f"Choose a fresh local configuration path: {config}")
    assets = work / "interactionbench-data"
    bindings = {key: sha256(code / path) for key, path in SCORE_SOURCES.items()}
    paths = {"sha256_046": "mcq/mcq_options_v4.jsonl", "sha256_048": "mcq/mcq_key_v4.jsonl"}
    bindings.update({key: sha256(data / path) for key, path in paths.items()})
    manifest = code / "SOURCE_MANIFEST.json"
    source = {
        "repository": UPSTREAM, "tree_sha": REVISION,
        "files": [{"path": path, "sha256": bindings[key]} for key, path in SCORE_SOURCES.items()],
    }
    if manifest.exists():
        existing = json.loads(manifest.read_bytes())
        if (existing.get("repository") != UPSTREAM or existing.get("tree_sha") != REVISION
                or existing.get("errors") or not all(row in existing.get("files", []) for row in source["files"])):
            raise ValueError(f"Existing source manifest does not match the pinned scorer: {manifest}")
    else:
        write_json(manifest, source)
    pts = assets / "frame-timestamps"
    catalog_inputs(data, pts, ffprobe, jobs)
    bindings.update(interaction_media_pts=str(pts), work_path_005=str(work / "runtime"),
                    work_path_006=str(work / "frames"), run_name_002="venus_omni_15",
                    memory_interaction_role="venus_omni_15", memory_work_path_002=str(work / "memory-runtime"),
                    memory_work_path_003=str(work / "frames"),
                    memory_sha256_007=bindings["sha256_046"], memory_sha256_008=bindings["sha256_047"],
                    memory_sha256_009=bindings["sha256_048"])
    output = {profile: assets / f"{profile.replace('/', '-')}.json" for profile in PROFILES}
    bindings.update(interaction_catalog=str(output["interactionbench"]),
                    memory_interaction_catalog=str(output["memory/interactionbench"]))
    prepared = work / "interaction-config.preparing.json"
    write_json(prepared, dict(model=str(model), benchmark_root=str(benchmark_root),
                              work_directory=str(work), bindings=bindings))
    for profile, relative in PROFILES.items():
        runner = subprocess.check_output([
            sys.executable, str(EVAL / "online_eval.py"), "prepare", "--config", str(prepared),
            "--bench", profile,
        ], text=True).strip()
        subprocess.run([
            sys.executable, str(Path(runner) / relative / "prepare_interaction_catalog.py"),
            "--output", str(output[profile]),
        ], check=True)
    config.parent.mkdir(parents=True, exist_ok=True)
    with config.open("x", encoding="utf-8") as stream:
        stream.write(prepared.read_text(encoding="utf-8"))
    prepared.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=os.getenv("REALTIME_VENUS_MODEL_PATH") or None,
                        help="Local checkpoint directory (defaults to REALTIME_VENUS_MODEL_PATH)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--work-directory", type=Path, default=Path("work/online"))
    parser.add_argument("--ffprobe", default=os.getenv("VENUS_FFPROBE", "ffprobe"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.model is None:
        parser.error("Pass --model or set REALTIME_VENUS_MODEL_PATH")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        prepare(args.benchmark_root.resolve(), args.model.expanduser().resolve(), args.config.resolve(),
                args.work_directory.resolve(), args.ffprobe, args.jobs)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
