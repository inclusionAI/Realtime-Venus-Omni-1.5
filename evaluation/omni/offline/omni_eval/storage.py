"""Commit one complete item at a time. Shard counts can change on resume."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path


def encode(value) -> bytes:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(encode(value)).hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def weights_key(base: Path, adapter: Path | None) -> str:
    # Avoid reading all base shards on every worker. Use immutable checkpoints.
    files = {}
    for path in sorted(base.iterdir()):
        if path.is_file() and path.suffix in {
            ".json",
            ".txt",
            ".py",
            ".model",
            ".bin",
            ".safetensors",
        }:
            info = path.stat()
            files[path.name] = (
                (info.st_size, info.st_mtime_ns)
                if path.suffix in {".bin", ".safetensors"}
                else _sha256(path)
            )
    if adapter is not None:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            files["adapter/" + name] = _sha256(adapter / name)
    return digest(files)


def protocol_key() -> str:
    source = Path(__file__).parent
    return digest(
        {p.relative_to(source).as_posix(): _sha256(p) for p in sorted(source.rglob("*.py"))}
    )


def commit(path: Path, contents: bytes, *, replace=False) -> None:
    """Link a fully written file into place. Never silently overwrite a prediction."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
            if replace:
                os.replace(tmp, path)
            else:
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    if path.read_bytes() != contents:
                        raise ValueError(
                            f"Conflicting {path.name}. Choose a fresh output directory."
                        ) from None
        finally:
            tmp.unlink(missing_ok=True)


class Store:
    def __init__(self, folder: Path, spec: dict, weights: str | None):
        self.folder = folder
        manifest = folder / "manifest.json"
        if weights is not None:
            commit(manifest, encode({"spec": spec, "weights": weights}))
        saved = json.loads(manifest.read_bytes())
        if saved["spec"] != spec:
            raise ValueError("Configuration, code or data changed. Use a fresh output directory.")
        self.token = digest(saved)

    def _file(self, identifier: str) -> Path:
        # IDs can include path separators, spaces or punctuation.
        return self.folder / "items" / (digest(identifier) + ".json")

    def load(self, identifier: str):
        path = self._file(identifier)
        if not path.exists():
            return None
        data = json.loads(path.read_bytes())
        if data["run"] != self.token or data["row"]["id"] != identifier:
            raise ValueError(f"Mismatched prediction for {identifier}")
        return data["row"]

    def save(self, identifier: str, row: dict):
        if "id" in row and row["id"] != identifier:
            raise ValueError("Prediction ID differs from input")
        commit(self._file(identifier), encode({"run": self.token, "row": dict(row, id=identifier)}))

    def collect(self, items: list[dict]) -> list[dict]:
        rows = [self.load(item["id"]) for item in items]
        missing = rows.count(None)
        if missing:
            raise ValueError(
                f"{missing} of {len(rows)} predictions missing. Resume inference first."
            )
        commit(self.folder / "predictions.jsonl", b"".join(map(encode, rows)))
        return rows
