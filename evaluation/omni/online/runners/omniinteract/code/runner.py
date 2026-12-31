"""Run the native Realtime-Venus-Omni-1.5 adapter on OmniInteract."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import re

from protocol import CODE, MANIFEST, PROTOCOL, REPO, SCENE_COUNTS, SCRATCH, digest, fingerprint, locked, read, save


def select_samples(names):
    rows = read(MANIFEST)
    if Counter(r["subset"] for r in rows) != SCENE_COUNTS:
        raise ValueError("Unexpected benchmark subset coverage")
    index = {r["output_name"]: r for r in rows}
    if len(index) != len(rows) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sample in the fixed manifest")
    missing = set(names) - index.keys()
    if missing:
        raise ValueError(f"Unknown benchmark sample(s): {', '.join(sorted(missing))}")
    return [r for r in rows if not names or r["output_name"] in names]


def bind_run(folder, model, adapter, dependencies, checkpoint_id, identity, source, samples, data):
    paths = [CODE / name for name in ("protocol.py", "runner.py", "media.py", "infer.py", "playout.py",
                                     "model_utils.py", "env.sh")]
    paths.extend([adapter, *dependencies])
    spec = dict(PROTOCOL, model=asdict(model), checkpoint_id=checkpoint_id,
                weights=identity, source=source.copy(), data_root=str(data),
                samples=[r["output_name"] for r in samples], manifest_sha256=digest(MANIFEST),
                code={str(p.relative_to(CODE)): digest(p) for p in paths})
    spec["id"] = fingerprint(spec)
    with locked(folder / ".run.lock"):
        path = folder / "protocol.json"
        if path.exists():
            if read(path) != spec or read(folder / "inputs.json") != samples:
                raise ValueError(f"Conflicting model, checkpoint, inputs or protocol in {folder}")
        else:
            save(folder / "inputs.json", samples)
            save(path, spec)
    return spec


def run_model(model, adapter, load, identify, *, checkpoints=False, dependencies=()):
    """Run one adapter. An adapter supplies identify(args), load(args, identity) and a Model."""
    adapter = Path(adapter).resolve()
    parser = argparse.ArgumentParser(description=f"{model.label} on the fixed OmniInteract protocol")
    commands = parser.add_subparsers(dest="action", required=True)
    infer = commands.add_parser("infer", help="run native inference")
    infer.add_argument("--run-dir", type=Path, required=True)
    infer.add_argument("--data-root", type=Path, default=REPO / "data")
    infer.add_argument("--sample", action="append", default=[], metavar="SUBSET/VIDEO")
    if checkpoints:
        infer.add_argument("--checkpoint-id", required=True, help="Display ID for the checkpoint")
    infer.add_argument("--scratch", type=Path, default=SCRATCH, help="local media and model staging cache")
    infer.add_argument("--shard-count", type=int, default=1)
    infer.add_argument("--shard-index", type=int, default=0)
    if checkpoints:
        infer.add_argument("--checkpoint", required=True, type=Path, help="merged HF checkpoint directory")
    args = parser.parse_args()
    folder = args.run_dir.resolve()
    args.run_dir = folder
    if folder.is_relative_to(REPO):
        parser.error("--run-dir must be outside the OmniInteract code directory")
    checkpoint_id = getattr(args, "checkpoint_id", None)
    if checkpoint_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", checkpoint_id):
        parser.error("--checkpoint-id must contain letters, digits, dots, underscores or hyphens")
    data = args.data_root.resolve(strict=True)
    rows = select_samples(args.sample)
    if not 0 <= args.shard_index < args.shard_count <= len(rows):
        parser.error("shard-index must be in [0, shard-count) and shard-count must not exceed selected videos")
    from infer import check_case, infer_video, split_samples

    args.scratch = args.scratch.resolve()
    identity = identify(args)
    spec = bind_run(folder, model, adapter, dependencies, checkpoint_id, identity, {"kind": "native"}, rows, data)
    cases = folder / "inference"
    selected = split_samples(rows, args.shard_count)[args.shard_index]
    pending = []
    for row in selected:
        case = cases / row["output_name"]
        if not (case / ".done").is_file():
            pending.append(row)
        else:
            check_case(case, spec["id"], model.key, check_wave=True)
    if pending:
        engine = load(args, identity)
        for row in pending:
            result = infer_video(engine, model, row, data, cases, args.scratch, spec["id"])
            print("SAVED", row["output_name"], result["steps"], result["text_steps"], flush=True)
    print(f"Shard {args.shard_index}: verified {len(selected)} videos, protocol {spec['id']}")
