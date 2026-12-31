"""Validate the released merged checkpoint for OmniMMI-PA."""

import os
from pathlib import Path

from safetensors import safe_open

from base import read, save
from venus_merged import merged_manifest, merged_weight_map


def verify(model):
    manifest = merged_manifest(model)
    root = Path(manifest["checkpoint"])
    weights = merged_weight_map(root)
    for name in manifest["shards"]:
        with safe_open(root / name, framework="pt", device="cpu") as shard:
            if set(shard.keys()) != {key for key, file in weights.items() if file == name}:
                raise ValueError(f"Checkpoint tensors differ from the weight map for {name}")
    return dict(manifest, verified=True, tensors=len(weights))


if __name__ == '__main__':
    proof = verify(Path(os.environ['WT']))
    path = Path(os.environ['RUN']) / 'CHECKPOINT_VERIFIED.json'
    if path.exists() and read(path) != proof:
        raise ValueError("Choose a new OpenMMI run name for the merged checkpoint")
    save(path, proof)
    print('Verified checkpoint tensors', proof['tensors'], flush=True)
