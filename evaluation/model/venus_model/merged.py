"""Load the combined Thinker and Talker from a local Realtime-Venus-Omni-1.5 release."""

import hashlib
import json
from functools import wraps
from pathlib import Path

try:
    from .thinker import load_thinker, require_transformers
except ImportError:
    from venus_thinker import load_thinker, require_transformers


def checkpoint_directory(path):
    root = Path(path).expanduser().resolve(strict=True)
    for candidate in (root, root / "Realtime-Venus-Omni-1.5", root / "ckpt"):
        if (candidate / "config.json").is_file():
            return candidate
    raise FileNotFoundError("Expected config.json in the Realtime-Venus-Omni-1.5 checkpoint")


def is_merged_checkpoint(root):
    return json.loads((root / "config.json").read_bytes()).get("model_type") == "venus_omni"


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def merged_weight_map(root):
    index = root / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_bytes())["weight_map"]
    else:
        tensors = json.loads((root / "weights.json").read_bytes())["tensors"]
        mapping = dict.fromkeys(tensors, "model.safetensors")
    if not mapping or any(Path(name).name != name or not name.endswith(".safetensors")
                          for name in mapping.values()):
        raise ValueError("Invalid weight map in the merged checkpoint")
    if {key.partition(".")[0] for key in mapping} != {"thinker", "talker"}:
        raise ValueError("The merged checkpoint must contain Thinker and Talker weights")
    return mapping


def merged_manifest(path):
    root = checkpoint_directory(path)
    if not is_merged_checkpoint(root):
        raise ValueError("Point model to the merged Realtime-Venus-Omni-1.5 checkpoint")
    files = sorted(path for path in root.iterdir() if path.is_file()
                   and path.suffix in {".py", ".json", ".jinja", ".txt"})
    shards = {name: (root / name).stat() for name in sorted(set(merged_weight_map(root).values()))}
    identity = {
        "checkpoint_files": {path.name: file_digest(path) for path in files},
        "shards": {name: info.st_size for name, info in shards.items()},
        "shard_mtimes_ns": {name: info.st_mtime_ns for name, info in shards.items()},
    }
    return {
        "checkpoint": str(root),
        "checkpoint_format": "venus_omni",
        "checkpoint_sha256": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
        **identity,
    }


def load_merged_checkpoint(path, *, with_talker, attn_implementation="sdpa"):
    from transformers import AutoModel

    root = checkpoint_directory(path)
    if not is_merged_checkpoint(root):
        raise ValueError("Point model to the merged Realtime-Venus-Omni-1.5 checkpoint")
    for name in sorted(set(merged_weight_map(root).values())):
        if not (root / name).is_file():
            raise FileNotFoundError(f"The merged checkpoint requires {name}")
    require_transformers()
    options = dict(
        model_of=lambda result: result.thinker,
        trust_remote_code=True, local_files_only=True, dtype="auto",
        attn_implementation=attn_implementation,
    )
    if not with_talker:
        options["skip_talker"] = True
    try:
        model = load_thinker(AutoModel.from_pretrained, str(root), **options)
    except TypeError as error:
        # The first HF snapshot accepted no skip_talker constructor argument.
        if "skip_talker" not in options or "unexpected keyword argument 'skip_talker'" not in str(error):
            raise
        options.pop("skip_talker")
        model = load_thinker(AutoModel.from_pretrained, str(root), **options)
    model.thinker.config.name_or_path = str(root)
    if model.generation_config is not None:
        model.thinker.generation_config = model.generation_config
    if not with_talker:
        model.talker = None
    elif model.talker is None:
        raise ValueError("The merged checkpoint did not load the Talker")
    return model.eval()


def init_merged_duplex(merged, *, device="cuda:0", configure_prefill=None, **settings):
    """Set the benchmark's streaming options on the checkpoint's native Duplex."""
    model = merged.thinker
    model.init_unified(preload_both_tts=False, device=device, duplex_config=settings)
    model.set_mode(merged.duplex_mode)
    duplex = model.duplex
    if configure_prefill is not None:
        configure_prefill(duplex)
    native_prepare = duplex.prepare
    native_prefill = duplex.streaming_prefill
    native_generate = duplex.streaming_generate

    @wraps(native_prepare)
    def prepare(prefix_system_prompt=None, suffix_system_prompt=None, *args, **kwargs):
        if suffix_system_prompt is None and prefix_system_prompt is not None:
            prefix_system_prompt = "<|im_start|>system\n" + prefix_system_prompt
            suffix_system_prompt = "<|im_end|>"
        return native_prepare(prefix_system_prompt, suffix_system_prompt, *args, **kwargs)

    @wraps(native_prefill)
    def prefill(audio_waveform=None, frame_list=None, text_list=None, max_slice_nums=1, batch_vision_feed=False):
        tokens = duplex.tokenizer.encode("".join(text_list), add_special_tokens=False) if text_list else []
        has_media = ((audio_waveform is not None and len(audio_waveform) > 0)
                     or (frame_list is not None and len(frame_list) > 0))
        if tokens and not has_media:
            if duplex.needs_finalize:
                raise RuntimeError("Finalize the previous Duplex unit before text prefill")
            if duplex.is_session_stop_set():
                return {"success": False, "reason": "Session has stopped"}
            duplex.decoder.register_unit_start()
            duplex.decoder.feed(duplex.decoder.embed_token(duplex.unit_token_id))
            duplex._current_unit_prefill_tokens = [duplex.unit_token_id]
            duplex.prefill_schema_tokens.append(duplex._current_unit_prefill_tokens)
            duplex.current_mode = "TEXT"
            result = {"success": True, "reason": ""}
        else:
            result = native_prefill(audio_waveform=audio_waveform, frame_list=frame_list,
                                    max_slice_nums=max_slice_nums, batch_vision_feed=batch_vision_feed)
        if result["success"] and tokens:
            embeds = duplex.decoder.embed_tokens(tokens)
            duplex.pending_logits, _ = duplex.decoder.feed(embeds, return_logits=True)
            duplex._current_unit_prefill_tokens.extend(tokens)
        return result

    @wraps(native_generate)
    def generate(*args, **kwargs):
        result = native_generate(*args, **kwargs)
        if duplex.needs_finalize:
            duplex.finalize_unit()
        return result

    duplex.prepare = prepare
    duplex.streaming_prefill = prefill
    duplex.streaming_generate = generate
    return duplex
