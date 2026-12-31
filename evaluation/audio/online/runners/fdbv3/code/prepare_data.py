"""Prepare FDB v3 from the public release with its original scoring sources."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

REVISION = "35c6a95dfb0070341b148498d590b589e0f0ce55"
AUDIO_ZIP_SHA256 = "37545bd896f81718136598cf5be25d42ea9aa22efcd91f58370938d05d7d672f"
SOURCE = f"https://raw.githubusercontent.com/DanielLin94144/Full-Duplex-Bench/{REVISION}"
RELEASE_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1SO_4MTazWQ_jvCx0dtmpQ-t40bdd07yz&export=download&confirm=t"
)
GOLD_SHA256 = "816bc3cb6266c0110ae55dfaca3676f0e894b5c2dca89210e5dc7f85338b4663"
RECORDING = re.compile(r"((?:ecommerce|finance|housing|travel)_\d+)_[a-zA-Z0-9-]+")

UPSTREAM_FILES = {
    "LICENSE": "3711f963c05d0be80d53e5923308a6dee31b203da23435c9cfb7c7b6e4dd5e19",
    "v3/benchmark_data_v2.json": GOLD_SHA256,
    "v3/evaluate_tool_calls.py": "5320e223b9cda55ec19255af7464d905788fdd3b09c206ff8aa29ede87753877",
    "v3/evaluate_pass_rate.py": "ad76a156d8bb0bb05629331993e2fcced22ba82fb096535b11fd194423ec9894",
}



def load_gold(upstream):
    raw = (upstream / "v3/benchmark_data_v2.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != GOLD_SHA256:
        raise ValueError("FDB v3 gold differs from the original public benchmark_data_v2.json")
    return {scenario["id"]: scenario for scenario in json.loads(raw)["scenarios"]}


def validate_recording(recording, scenarios):
    match = RECORDING.fullmatch(recording)
    if not match or match[1] not in scenarios:
        raise ValueError(f"Unknown FDB v3 recording: {recording!r}")
    return match[1]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


@contextmanager
def result_lock(path):
    """Prevent inference and scoring from publishing into the same split concurrently."""
    with (path / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Inference or scoring is already using {path}") from exc
        yield



def prepare_upstream(directory):
    for relative, expected in UPSTREAM_FILES.items():
        path = directory / relative
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        with urlopen(f"{SOURCE}/{relative}", timeout=60) as response:
            data = response.read(1_000_001)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Published file did not match its fingerprint: {relative}")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        partial.write_bytes(data)
        partial.replace(path)
    return load_gold(directory)


def extract_recordings(archive_path, destination, gold):
    digest = hashlib.sha256()
    with archive_path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != AUDIO_ZIP_SHA256:
        raise ValueError("The audio ZIP differs from the original FDB v3 release")
    with ZipFile(archive_path) as archive:
        members = {}
        scenarios = set()
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if len(path.parts) < 2 or path.name != "input.wav" or "__MACOSX" in path.parts:
                continue
            recording = path.parent.name
            scenarios.add(validate_recording(recording, gold))
            if recording in members or member.is_dir() or not 44 < member.file_size <= 128 * 1024 * 1024:
                raise ValueError(f"Invalid or duplicate input WAV for {recording}")
            members[recording] = member
        if len(members) != 100 or len(scenarios) != 79:
            raise ValueError(f"Expected 100 recordings across 79 scenarios, found {len(members)} across {len(scenarios)}")
        with TemporaryDirectory(dir=destination.parent) as tmp:
            staging = Path(tmp) / destination.name
            for recording, member in sorted(members.items()):
                path = staging / recording / "input.wav"
                path.parent.mkdir(parents=True)
                with archive.open(member) as source, path.open("wb") as target:
                    shutil.copyfileobj(source, target)
            staging.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--audio-zip", type=Path, help="Use a previously downloaded official ZIP")
    args = parser.parse_args()

    data = args.data_dir.resolve()
    gold = prepare_upstream(data / "Full-Duplex-Bench")
    destination = data / "fdb_v3_data_released"
    if destination.exists():
        paths = list(destination.glob("*/input.wav"))
        scenarios = {validate_recording(path.parent.name, gold) for path in paths if path.is_file()}
        if len(paths) == 100 and len(scenarios) == 79 and all(path.is_file() for path in paths):
            print(destination)
            return
        raise ValueError(f"Choose a new data directory or complete the existing extraction in {destination}")
    if args.audio_zip:
        extract_recordings(args.audio_zip, destination, gold)
    else:
        archive = data / "fdb_v3_data_released.zip"
        if not archive.exists():
            print("Downloading the public FDB v3 audio release", flush=True)
            partial = archive.with_suffix(".partial")
            with urlopen(RELEASE_URL, timeout=60) as response, partial.open("wb") as target:
                shutil.copyfileobj(response, target)
            if not is_zipfile(partial):
                raise ValueError("The download was incomplete. Download the official ZIP and pass --audio-zip.")
            partial.replace(archive)
        extract_recordings(archive, destination, gold)
    print(destination)


if __name__ == "__main__":
    main()
