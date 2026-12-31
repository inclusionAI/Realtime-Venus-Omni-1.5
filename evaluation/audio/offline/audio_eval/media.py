import hashlib
import json
from pathlib import Path


def load_rows(data_file: Path, audio_dir: str, limit: int):
    """Read a single JSONL, attach ``index`` and a resolved ``audio_path``."""
    rows = []
    with data_file.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "WavPath" not in row:
                raise ValueError(f"JSONL line {line_number} is missing WavPath")
            rows.append(row)
    if limit > 0:
        rows = rows[:limit]

    base = Path(audio_dir) if audio_dir else data_file.parent
    for index, row in enumerate(rows):
        paths = row["WavPath"]
        row["index"] = index
        if isinstance(paths, list):
            if not paths:
                raise ValueError(f"Empty WavPath list at index {index}")
            row["audio_path"] = [_resolve_audio_path(Path(name), base) for name in paths]
        else:
            row["audio_path"] = _resolve_audio_path(Path(paths), base)
    return rows


def _resolve_audio_path(filename: Path, base: Path) -> str:
    """Resolve audio relative to the selected directory, then the working directory."""
    if filename.is_absolute():
        candidates = [filename]
    else:
        candidates = [base / filename, Path.cwd() / filename, filename]
    for candidate in dict.fromkeys(candidates):
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        "audio file not found: "
        f"WavPath={filename} bases=[audio_dir={base}]"
    )


def input_fingerprint(rows) -> str:
    """Identify the ordered annotations and the contents of each input clip."""
    digest = hashlib.sha256()
    media_hashes = {}
    for row in rows:
        clips = row["audio_path"]
        clips = [clips] if isinstance(clips, str) else clips
        hashes = []
        for clip in clips:
            path = Path(clip).resolve()
            if path not in media_hashes:
                audio = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        audio.update(block)
                media_hashes[path] = audio.hexdigest()
            hashes.append(media_hashes[path])
        annotations = {key: value for key, value in row.items() if key != "audio_path"}
        digest.update(json.dumps([annotations, hashes], sort_keys=True, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def make_message(row, system_prompt="You are a helpful assistant."):
    """Build one batched message list for pure-audio inference.

    A conversation list is returned so ``msgs`` becomes
    ``[[...], [...], ...]`` -- ``chat()`` detects batch mode via
    ``isinstance(msgs[0], list)`` (``modeling_minicpmo.py:1093``).
    """
    import librosa

    paths = row["audio_path"]
    paths = [paths] if isinstance(paths, str) else paths
    content = [librosa.load(path, sr=16000, mono=True)[0] for path in paths]
    prompt = str(row.get("prompt") or "").strip()
    messages = []
    system_prompt = str(row.get("system_prompt") or system_prompt).strip()
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if prompt:
        content.append(prompt)
    messages.append({"role": "user", "content": content})
    return messages
