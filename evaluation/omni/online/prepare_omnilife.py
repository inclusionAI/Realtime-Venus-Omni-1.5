"""Build a shared Omni-Life catalog and local bindings from the r3.4 dataset."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HELPERS = Path(__file__).resolve().parent / "runners/omni-life/dependencies"
sys.path[:0] = [str(HELPERS / "duplex_eval"), str(Path(__file__).resolve().parents[1])]
from omnilife_data_score import file_hash, project


def prepare(root, config, output, audio_index):
    dataset = root / "sources/OmniLife"
    index = audio_index or dataset / "task_audio/index.json"
    for path in (config, output, output.with_suffix(".manifest.json")):
        if path.exists():
            raise FileExistsError(f"Choose a new file rather than overwriting {path}")
    values = {
        "sha256_078": file_hash(dataset / "scenes.csv"),
        "sha256_079": file_hash(dataset / "protocol/streaming-scoring.json"),
        "sha256_080": file_hash(dataset / "protocol/semantic-judge.json"),
        "sha256_083": file_hash(index),
        "sha256_084": file_hash(HELPERS / "streaming-system-cf65a7b1.txt"),
    }
    project(SimpleNamespace(dataset=dataset, audio_index=index, code=HELPERS, out=output),
            protocol_hash=values["sha256_079"], scenes_hash=values["sha256_078"],
            audio_index_hash=values["sha256_083"], prompt_hash=values["sha256_084"])
    values.update(omnilife_catalog=str(output), sha256_093=file_hash(output))
    config.parent.mkdir(parents=True, exist_ok=True)
    with config.open("x", encoding="utf-8") as stream:
        json.dump(dict(benchmark_root=str(root), bindings=values), stream, indent=2)
        stream.write("\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--benchmark-root", type=Path, default=Path("assets/benchmark_tree"))
    cli.add_argument("--config", type=Path, default=Path("omnilife.local.json"))
    cli.add_argument("--output", type=Path, default=Path("work/omnilife/catalog.jsonl"))
    cli.add_argument("--audio-index", type=Path, help="Task audio index, for example task_audio/index.json")
    args = cli.parse_args()
    try:
        prepare(args.benchmark_root.resolve(), args.config.resolve(), args.output.resolve(),
                args.audio_index.resolve() if args.audio_index else None)
    except (OSError, KeyError, ValueError) as exc:
        cli.error(str(exc))
    print(f"Prepared both Omni-Life modes. Use --config {args.config}")


if __name__ == "__main__":
    main()
