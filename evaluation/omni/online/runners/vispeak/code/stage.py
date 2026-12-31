"""Bind a ViSpeak run to the existing merged checkpoint."""

import json
import os
from pathlib import Path

from venus_merged import merged_manifest

manifest = merged_manifest(os.environ["W"])
for name in ("T", "V", "Z"):
    output = Path(os.environ[name]) / "CHECKPOINT_VERIFIED.json"
    if output.exists() and json.loads(output.read_bytes()) != manifest:
        raise ValueError("Choose a new ViSpeak run name for the merged checkpoint")
    output.write_text(json.dumps(manifest, indent=2) + "\n")
print("Verified merged ViSpeak checkpoint", flush=True)
