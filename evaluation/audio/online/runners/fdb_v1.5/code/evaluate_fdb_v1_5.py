"""Replay FDB v1.5 audio against one duplex server."""

import argparse
import os
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from duplex_client import (
    MiniCPMOBackendClient,
    _load_audio_16k_mono,
    build_minicpmo_backend_ws_url,
)

BASE = Path(__file__).resolve().parents[1]
DEFAULTS = json.loads((BASE / "protocol/config.json").read_text())
TASKS = tuple(DEFAULTS["tasks"])


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", "--tasks", action="append", choices=TASKS, required=True)
    p.add_argument("--sample_ids", nargs="+")
    p.add_argument("--limit", type=int, default=0, help="Maximum cases per task")
    variant = p.add_mutually_exclusive_group()
    variant.add_argument("--prefix", choices=["", "clean_"], default="")
    variant.add_argument("--paired", action="store_true")
    p.add_argument("--server_url", help="Use one shared server for all tasks")
    p.add_argument(
        "--check",
        "--dry-run",
        action="store_true",
        help="Validate inputs without inference",
    )
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--insecure_ssl", action="store_true")
    p.add_argument("--data_root", "--root_dir_path", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, default=BASE / "outputs")
    p.add_argument("--ref_audio", type=Path, default=BASE / "code/backend/assets/ref_audio/HT_ref_audio.wav")
    p.add_argument("--system_prompt", type=Path, default=BASE / "system_prompt.txt")
    for key, value in DEFAULTS.items():
        if isinstance(value, (int, float)):
            p.add_argument("--" + key, type=type(value), default=value)
    a = p.parse_args()
    if len(a.task) != 1:
        p.error("Specify exactly one task per run")
    a.task = a.task[0]
    if a.limit < 0 or a.frame_ms not in (500, 1000) or a.audio_retry_attempts < 1:
        p.error("Use a nonnegative limit, 500/1000 ms frames and at least one attempt")
    if (
        min(a.audio_retry_seconds, a.post_silence_seconds, a.wait_after_send) < 0
        or a.response_timeout <= 0
    ):
        p.error("Invalid timeout or delay")
    a.data_root = a.data_root.resolve()
    a.output_dir = a.output_dir.resolve()
    if a.output_dir == a.data_root or a.data_root in a.output_dir.parents:
        p.error("Keep the output directory outside the dataset")
    return a


def discover(a, task):
    folder = a.data_root / task
    ids = {p.name for p in folder.iterdir() if p.name.isdecimal()}
    selected = set(a.sample_ids or ids)
    if not selected or selected - ids:
        raise ValueError(
            f"{task}: empty selection or missing IDs {sorted(selected - ids)}"
        )
    samples = sorted(selected, key=lambda n: (int(n), n))[: a.limit or None]
    paths = [folder / n / (a.prefix + "input.wav") for n in samples]

    def validate(path):
        meta = sf.info(path)
        if meta.frames < 1 or meta.samplerate < 1:
            raise ValueError(f"Invalid audio: {path}")

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(validate, paths))
    return paths


def write(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(data, encoding="utf-8")
    temp.replace(path)


def jsonl(records):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def replay(a, url, source, options):
    directory = a.output_dir / source.parent.parent.name / source.parent.name
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (a.prefix + "output.wav")
    result = target.with_suffix(".json")
    events = directory / (a.prefix + "events.jsonl")
    signature = {k: v for k, v in options.items() if k != "ref_audio"}
    signature["reference_sha256"] = hashlib.sha256(
        options["ref_audio"].tobytes()
    ).hexdigest()
    signature["source_id"] = hashlib.sha256(os.fsencode(source)).hexdigest()
    signature["input_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    signature["input_mtime_ns"] = source.stat().st_mtime_ns
    signature["stop_on_turn_end"] = True
    signature["server"] = url
    signature["local_model"] = os.getenv("FDB_LOCAL_MODEL")
    if not a.overwrite and result.exists() and target.exists() and events.exists():
        old = json.loads(result.read_text())
        if (
            "error" not in old
            and old.get("input_path") == str(source.relative_to(a.data_root))
            and old.get("settings") == signature
            and old.get("audio_sha256") == hashlib.sha256(target.read_bytes()).hexdigest()
        ):
            print("[SKIP]", source.relative_to(a.data_root))
            return old
        if "error" not in old:
            raise ValueError(
                f"Source or inference settings changed. Choose a fresh --output_dir: {directory}"
            )
    result.unlink(missing_ok=True)
    for attempt in range(1, a.audio_retry_attempts + 1):
        print(
            f"[RUN] {source.relative_to(a.data_root)} -> {target.relative_to(a.output_dir)} | attempt={attempt}"
        )
        client = MiniCPMOBackendClient(
            server_url=url, inp=source, out=target, **options
        )
        record = client.run()
        record.update(
            input_path=str(source.relative_to(a.data_root)),
            audio_output_path=str(target.relative_to(a.output_dir))
            if record.get("audio_output_path")
            else None,
            settings=signature,
            attempt=attempt,
            text_output_path=str(target.with_suffix(".txt").relative_to(a.output_dir))
            if target.with_suffix(".txt").is_file()
            else None,
            events_path=str(events.relative_to(a.output_dir)),
        )
        if "error" in record:
            for root, label in (
                (a.data_root, "<data_root>"),
                (a.output_dir, "<output_dir>"),
                (BASE, "<benchmark>"),
            ):
                record["error"] = record["error"].replace(str(root), label)
        write(events, jsonl(client.events))
        if "error" not in record and target.is_file():
            record["audio_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
            break
        record.setdefault("error", "Missing output WAV")
        if attempt < a.audio_retry_attempts:
            time.sleep(a.audio_retry_seconds)
    if "error" in record:
        record["audio_output_path"] = None
    write(result, json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return record


def main():
    a = arguments()
    local_port = os.getenv("FDB_LOCAL_PORT")
    if local_port and (a.server_url or a.frame_ms != 500):
        raise SystemExit("Local mode manages its own URL and requires 500 ms frames")
    url = build_minicpmo_backend_ws_url(
        f"ws://127.0.0.1:{local_port}"
        if local_port
        else a.server_url or "ws://127.0.0.1:22500"
    )
    options = {
        k: getattr(a, k)
        for k in (
            "frame_ms",
            "length_penalty",
            "listen_prob_scale",
            "max_slice_nums",
            "post_silence_seconds",
            "wait_after_send",
            "response_timeout",
            "insecure_ssl",
        )
    }
    options.update(
        system_prompt=a.system_prompt.read_text(encoding="utf-8").rstrip("\n"),
        ref_audio=_load_audio_16k_mono(a.ref_audio),
    )
    variants = ("", "clean_") if a.paired else (a.prefix,)
    for prefix in variants:
        a.prefix = prefix
        paths = discover(a, a.task)
        print(f"{a.task}: {len(paths)} {prefix}input.wav cases, {url}, {a.frame_ms} ms")
        if a.check:
            continue
        records = [replay(a, url, path, options) for path in paths]
        write(a.output_dir / (prefix + "predictions.jsonl"), jsonl(records))
        failures = sum("error" in r for r in records)
        print(f"Completed {len(paths) - failures}/{len(paths)} cases")
        if failures:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
