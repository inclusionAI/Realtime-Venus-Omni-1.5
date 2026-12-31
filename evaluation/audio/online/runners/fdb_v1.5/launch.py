"""Launch the bundled Full-Duplex-Bench v1.5 audio evaluator."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from fdb_split import RELEASE, validate_full_split


RUNTIME = Path(__file__).resolve().parent
DATA = Path("__VENUS_AUDIO_FDB_DATA_ROOT__")
REFERENCE_AUDIO = Path("__VENUS_AUDIO_FDB_REFERENCE_AUDIO__")
MODEL = Path("__VENUS_MODEL__")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "smoke"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check", action="store_true", help="Validate inputs using the upstream client")
    parser.add_argument("--task", action="append")
    parser.add_argument("--sample-ids", "--sample_ids", nargs="+")
    parser.add_argument("--limit", type=int)
    protocol = RUNTIME / "protocol/config.json"
    launcher = RUNTIME / "code/launch.sh"
    if not launcher.is_file() or not protocol.is_file():
        parser.error("Missing bundled FDB v1.5 launcher or protocol")
    config = json.loads(protocol.read_text(encoding="utf-8"))
    # Mirror the client's numeric protocol arguments without duplicating defaults.
    overrides = {key: type(value) for key, value in config.items() if type(value) in (int, float)}
    overrides["system_prompt"] = Path
    for key, value_type in overrides.items():
        parser.add_argument("--" + key.replace("_", "-"), "--" + key, type=value_type)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--insecure-ssl", "--insecure_ssl", action="store_true")
    parser.add_argument("--prefix", choices=("", "clean_"), help="Replay just one variant instead of both")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--with-server", action="store_true")
    backend.add_argument("--server-url", "--server_url")
    args = parser.parse_args()

    if not DATA.is_dir() or not REFERENCE_AUDIO.is_file():
        parser.error("Configure the local FDB data directory and reference WAV")
    checks_only = args.check or args.action == "check"
    use_server = args.with_server or (not checks_only and not args.server_url)
    if use_server and (args.frame_ms if args.frame_ms is not None else config["frame_ms"]) != 500:
        parser.error("--with-server requires 500 ms frames")
    if use_server and not MODEL.is_dir():
        parser.error("Configure the local merged model for --with-server")
    supported = config.get("tasks")
    if (not isinstance(supported, list) or not all(isinstance(task, str) for task in supported)
            or sorted(supported) != sorted(RELEASE)):
        parser.error("The FDB v1.5 protocol must list all four release tasks")
    tasks = list(dict.fromkeys(args.task or (supported[:1] if args.action == "smoke" else supported)))
    if set(tasks) - set(supported):
        parser.error("Unknown task. See the tasks list in the local FDB protocol")
    if args.sample_ids and len(tasks) != 1:
        parser.error("--sample-ids requires one task")
    if args.output_dir is None and not checks_only:
        parser.error("--output-dir is required for inference")
    limit = args.limit if args.limit is not None else (1 if args.action == "smoke" else 0)
    if limit < 0:
        parser.error("--limit must be nonnegative")
    if args.action == "smoke":
        split = "smoke"
    elif limit or args.sample_ids:
        split = "partial"
    else:
        split = "full"
        try:
            validate_full_split(DATA, tasks)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    output = (args.output_dir or Path("runs/fdb_v1.5")).resolve() / split
    env = dict(os.environ, PYTHON_BIN=sys.executable)
    if use_server:
        from venus_model.merged import checkpoint_directory, is_merged_checkpoint
        from venus_thinker import require_transformers

        require_transformers()
        model = checkpoint_directory(MODEL)
        if not is_merged_checkpoint(model):
            parser.error("Configure the merged Realtime-Venus-Omni-1.5 checkpoint")
        env["MODEL_PATH"] = str(model)
        options = ["--with-server"]
    elif args.server_url:
        options = ["--server_url", args.server_url]
    else:
        options = []
    options.extend(("--data_root", str(DATA), "--ref_audio", str(REFERENCE_AUDIO),
                    "--limit", str(limit)))
    for key in overrides:
        value = getattr(args, key)
        if value is not None:
            options.extend(("--" + key, str(value.resolve() if isinstance(value, Path) else value)))
    if args.overwrite:
        options.append("--overwrite")
    if args.insecure_ssl:
        options.append("--insecure_ssl")
    if args.sample_ids:
        options.extend(("--sample_ids", *args.sample_ids))
    if args.prefix is not None:
        options.extend(("--prefix", args.prefix))
    else:
        options.append("--paired")
    if checks_only:
        options.append("--check")
    if not checks_only:
        # A partial or interrupted replay must never leave a previous aggregate in place.
        (output / "scores.json").unlink(missing_ok=True)
    # The upstream client accepts one task and writes a predictions.jsonl per run.
    for task in tasks:
        subprocess.run(["bash", str(launcher), *options, "--task", task, "--output_dir", str(output / task)],
                       cwd=RUNTIME, env=env, check=True)


if __name__ == "__main__":
    main()
