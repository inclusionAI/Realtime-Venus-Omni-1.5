"""Run one benchmark or the complete suite with a single local checkpoint."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

from venus_model import checkpoint_directory

from .model import Engine, adapter_mode, validate_weights
from .storage import Store, commit, digest, encode, protocol_key, weights_key

BENCHMARKS = (
    "daily_omni",
    "worldsense",
    "omnivideobench",
    "lvomnibench",
    "streamingbench",
    "ovobench",
    "proactivevideoqa",
    "omnipro",
)
DUAL = {"streamingbench", "ovobench"}


def jobs(bench, window):
    for name in BENCHMARKS if bench == "all" else [bench]:
        if window != "recent16":
            yield name, "official"
        if window != "official" and name in DUAL:
            yield name, "recent16"


def resolve(parent: Path, value: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a non-empty path")
    return (parent / Path(value).expanduser()).resolve()


def load_inputs(module, root, options, window, limit):
    items, seen = [], set()
    for item in module.samples(root, options, window):
        key = item["id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"Invalid or duplicate item ID {key!r}")
        seen.add(key)
        items.append(item)
        if len(items) == limit:
            break
    if not items:
        raise ValueError("No samples found")
    return items


MEDIA_FIELDS = ("video", "video_path", "audio")


def input_key(items, root, options):
    """Bind content and filenames, independently of a worker's mount point."""

    def relative(record):
        row = record.copy()
        for field in MEDIA_FIELDS:
            if field in row and isinstance(row[field], str):
                path = Path(row[field])
                if path.is_absolute():
                    row[field] = path.relative_to(root).as_posix()
        if "probes" in row:
            row["probes"] = [relative(probe) for probe in row["probes"]]
        return row

    settings = {key: value for key, value in options.items() if key != "judgments"}
    for key in ("prompts", "probe_times"):
        if settings.get(key):
            settings[key] = digest(Path(settings[key]).read_text(encoding="utf-8"))
    return digest([[relative(item) for item in items], settings])


def check_tools(name):
    """Detect missing executables and wrappers that invoke the wrong binary."""
    required = {
        "streamingbench": ("ffmpeg",),
        "ovobench": ("ffmpeg",),
        "proactivevideoqa": ("ffmpeg", "ffprobe"),
        "omnipro": ("ffmpeg", "ffprobe"),
    }
    for tool in required.get(name, ()):
        try:
            process = subprocess.run(
                [tool, "-version"], capture_output=True, text=True, check=True, timeout=15
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"Install FFmpeg and check {tool} on PATH") from exc
        if not process.stdout.startswith(f"{tool} version "):
            raise RuntimeError(f"Expected {tool} on PATH. Verify the output of {tool} -version.")


def check_media(items):
    paths = {
        Path(record[field])
        for item in items
        for record in (item, *item.get("probes", []))
        for field in MEDIA_FIELDS
        if record.get(field)
    }
    missing = sorted(path for path in paths if not path.is_file())
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing media files, first is {missing[0]}")
    return len(paths)


def run(args, engine_factory=Engine):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    parent = args.config.resolve().parent
    output = resolve(parent, config["output"])
    base = resolve(parent, config["model"]["path"])
    try:
        base = checkpoint_directory(base)
    except FileNotFoundError:
        if args.command == "run":
            raise
    adapter = config["model"].get("adapter")
    adapter = resolve(parent, adapter) if adapter is not None else None
    model = weights = active_mode = None
    if args.command == "run":
        validate_weights(base, adapter)
        weights = weights_key(base, adapter)

    pending = None
    for name, window in jobs(args.bench, args.window):
        if args.command in {"run", "check"}:
            check_tools(name)
        module = importlib.import_module(f".benchmarks.{name}", package=__package__)
        section = config["benchmarks"][name]
        root = resolve(parent, section["root"])
        options = dict(section.get("options", {}))
        for field in ("prompts", "probe_times", "judgments"):
            if options.get(field) is not None:
                options[field] = str(resolve(parent, options[field]))
        items = load_inputs(module, root, options, window, args.limit)
        tag = f"{name}/{window}"
        if args.command == "check":
            print(f"{tag}  {len(items)} items  {check_media(items)} files")
            continue

        folder = output / name / window
        if args.limit:
            folder = folder / f"first-{args.limit}"
        mode = adapter_mode(name, adapter)
        spec = {
            "adapter_mode": mode,
            "benchmark": name,
            "window": window,
            "count": len(items),
            "limit": args.limit,
            "inputs": input_key(items, root, options),
            "code": protocol_key(),
            "checkpoint": digest([base.name, adapter.name if adapter else None]),
        }
        store = Store(folder, spec, weights)
        if args.command == "run":
            assigned = items[args.rank :: args.shards]
            prefix = f"{tag} worker {args.rank + 1}/{args.shards}"
            print(f"{prefix}  {len(assigned)} assigned", flush=True)
            for index, item in enumerate(assigned, 1):
                if store.load(item["id"]) is None:
                    if model is not None and active_mode != mode:
                        model = None
                        gc.collect()
                    if model is None:
                        if "LOCAL_RANK" in os.environ:
                            import torch

                            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
                        model = engine_factory(base, adapter, mode=mode)
                        active_mode = mode
                    with tempfile.TemporaryDirectory(prefix="eval-") as tmp:
                        row = module.predict(item, model, Path(tmp), options, window)
                    store.save(item["id"], row)
                if index == 1 or index % 10 == 0 or index == len(assigned):
                    print(f"{prefix}  {index}/{len(assigned)}", flush=True)
            continue

        rows = store.collect(items)
        if args.command == "collect":
            print(f"{tag}  {len(rows)} predictions")
            continue
        try:
            result = module.score(rows, options, window)
        except (FileNotFoundError, ValueError) as exc:
            if name == "proactivevideoqa" and args.bench == "all":
                print(f"{tag}  {exc}", flush=True)
                pending = exc
                continue
            raise
        if not math.isfinite(result["score"]):
            raise ValueError("Non-finite benchmark score")
        report = dict(result, benchmark=name, window=window, items=len(items), limit=args.limit)
        commit(folder / "scores.json", encode(report), replace=True)
        print(f"{tag}  {result['score']:.2f}  ({len(rows)} items)")

    if pending is not None:
        raise pending


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Show benchmark names")
    for command, help_text in (
        ("check", "Validate input records and check media files"),
        ("run", "Run or resume prediction"),
        ("collect", "Join complete predictions in annotation order"),
        ("score", "Collect complete predictions and write metrics"),
    ):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--config", type=Path, required=True)
        sub.add_argument("--bench", choices=(*BENCHMARKS, "all"), required=True)
        sub.add_argument("--window", choices=("official", "recent16", "both"), default="official")
        sub.add_argument("--limit", type=int, help="Use the first N items in a separate directory")
        if command == "run":
            sub.add_argument("--shards", type=int, default=os.getenv("WORLD_SIZE", "1"))
            sub.add_argument("--rank", type=int, default=os.getenv("RANK", "0"))
    args = parser.parse_args(argv)
    if args.command == "list":
        return args
    if args.limit is not None and args.limit <= 0:
        parser.error("limit must be positive")
    if args.command == "run" and not 0 <= args.rank < args.shards:
        parser.error("rank must be in [0, shards)")
    if args.window != "official" and args.bench not in DUAL | {"all"}:
        parser.error("recent16 applies to streamingbench and ovobench")
    return args


def main():
    args = parse_args()
    if args.command == "list":
        print(*BENCHMARKS, sep="\n")
        return
    run(args)
