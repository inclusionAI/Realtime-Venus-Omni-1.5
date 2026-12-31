"""Launch one or more audio inference tasks from any working directory."""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from .benchmarks import TASKS
from .media import load_rows

PATH_KEYS = ("model_path", "sharegpt_dir", "openaudio_dir", "output_dir", "data_file", "audio_dir")


def data_command():
    from .public_data import prepare, score

    parser = argparse.ArgumentParser(description="Prepare or score a public offline audio split")
    parser.add_argument("action", choices=("prepare", "score"))
    parser.add_argument("--bench", choices=TASKS, required=True)
    parser.add_argument("--source", nargs="+", type=Path, help="Ordered local JSON, JSONL or Parquet inputs")
    parser.add_argument("--audio-root", type=Path, help="Resolve source media paths relative to this directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="Prepare only the first N samples for a smoke test")
    parser.add_argument("--labels", type=Path, help="Prepared JSONL")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--public-source", nargs="+", type=Path, help="Export with the original public columns")
    parser.add_argument("--aif-evaluator", type=Path, metavar="SCRIPT",
                        help="Score an MMAU-Pro instruction following split using a trusted official script")
    args = parser.parse_args()
    if args.action == "prepare":
        if args.aif_evaluator:
            parser.error("--aif-evaluator is only available for score")
        if not args.source:
            parser.error("prepare requires --source")
        if args.limit < 0:
            parser.error("--limit must be nonnegative")
        prepare(args.bench, args.source, args.output.resolve(), args.audio_root, limit=args.limit)
    else:
        if args.limit:
            parser.error("Prepare a limited split before scoring it")
        if not args.labels or not args.predictions:
            parser.error("score requires --labels and --predictions")
        if args.public_source and args.bench not in ("mmau_test", "mmar", "mmau_pro"):
            parser.error("Official export is available for MMAU, MMAR and MMAU-Pro")
        score(args.bench, args.labels, args.predictions, args.output,
              public_source=args.public_source, aif_evaluator=args.aif_evaluator)


def main():
    if sys.argv[1:2] in (["prepare"], ["score"]):
        return data_command()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "run"], help="See also prepare --help and score --help")
    p.add_argument("--config", type=Path)
    p.add_argument("--bench", nargs="+", required=True, choices=[*TASKS, "all"])
    for key in PATH_KEYS:
        p.add_argument("--" + key, type=Path, default=os.getenv(key.upper()) or None)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--system_prompt", default="You are a helpful assistant.")
    p.add_argument("--dry-run", action="store_true", help="Print commands without writing files")
    initial = p.parse_args()
    if initial.config:
        file = initial.config.expanduser().resolve()
        config = json.loads(file.read_text(encoding="utf-8"))
        paths = set(PATH_KEYS)
        valid = paths | {"batch_size", "max_new_tokens", "num_beams", "system_prompt"}
        if not isinstance(config, dict) or set(config) - valid:
            p.error("Invalid configuration. See config.example.json for supported keys.")
        for key in paths & config.keys():
            if config[key] in (None, ""):
                del config[key]
                continue
            if not isinstance(config[key], str):
                p.error(f"{key} must be a string")
            config[key] = (file.parent / Path(config[key]).expanduser()).resolve()
        p.set_defaults(**config)
    a = p.parse_args()
    if a.action == "check" and a.dry_run:
        p.error("--dry-run is only valid with run")
    if "all" in a.bench and len(a.bench) != 1:
        p.error("Use all alone")
    tasks = list(TASKS) if a.bench == ["all"] else list(dict.fromkeys(a.bench))
    if a.data_file and len(tasks) != 1:
        p.error("--data_file requires one task")
    if min(a.batch_size, a.max_new_tokens, a.num_beams) < 1 or a.limit < 0:
        p.error("Counts must be positive and --limit must be nonnegative")
    if not a.model_path:
        p.error("Specify --model_path")
    if a.action == "run" and not a.output_dir:
        p.error("Specify --output_dir")
    model = a.model_path.expanduser().resolve()
    locations = {"share": a.sharegpt_dir, "open": a.openaudio_dir}
    jobs = []
    for task in tasks:
        spec = TASKS[task]
        directory = locations[spec.DATA_GROUP]
        if a.data_file:
            source = a.data_file
        elif directory:
            directory = directory.expanduser()
            source = directory / spec.INPUT
            nested = directory / task / spec.INPUT
            if spec.DATA_GROUP == "open" and not source.exists() and nested.is_file():
                source = nested
        else:
            option = "sharegpt_dir" if spec.DATA_GROUP == "share" else "openaudio_dir"
            p.error(f"{task}: specify --{option} or use --data_file for a single task")
        source = source.expanduser().resolve()
        if not a.dry_run:
            if not model.is_dir() or not source.is_file():
                p.error(f"{task}: missing checkpoint or input file")
            try:
                rows = load_rows(source, a.audio_dir, a.limit)
                if not rows:
                    raise ValueError("empty input")
            except (ValueError, OSError, TypeError) as error:
                p.error(f"{task}: {error}")
            print(f"[{task}] check passed", flush=True)
        if a.action == "check":
            continue
        output = a.output_dir.expanduser().resolve() / task / spec.OUTPUT
        if output.resolve() == source:
            p.error("Output must differ from input")
        cmd = [sys.executable, "-m", "audio_eval.inference", "--model_path", str(model),
               "--data_file", str(source), "--output", str(output)]
        for key in ("batch_size", "max_new_tokens", "num_beams", "limit", "system_prompt"):
            cmd.extend(["--" + key, str(getattr(a, key))])
        if a.audio_dir:
            cmd.extend(["--audio_dir", str(a.audio_dir.expanduser().resolve())])
        if a.dry_run:
            print(shlex.join(cmd))
            continue
        jobs.append(cmd)
    for cmd in jobs:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH")]))
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
