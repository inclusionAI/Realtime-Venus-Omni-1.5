from __future__ import annotations

import json
import os
from pathlib import Path


def atomic_jsonl_dump(value: list[dict] | dict, path: Path, *, json_array: bool = False) -> None:
    """Atomically write JSONL or an array for an upstream scorer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        if json_array:
            json.dump(value, handle, ensure_ascii=False)
            handle.write("\n")
        else:
            for item in ([value] if isinstance(value, dict) else value):
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(temporary, path)
