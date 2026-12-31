"""Inference for a local checkpoint and optional LoRA adapter."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

from venus_model import checkpoint_directory, load_checkpoint

from .media import MediaProtocol, PreparedMedia, normalize_response, prepare_media


def validate_weights(base: Path, adapter: Path | None) -> None:
    checkpoint_directory(base)
    if adapter is not None:
        config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        if config.get("peft_type") != "LORA":
            raise ValueError("Expected a PEFT LoRA adapter")
        weights = adapter / "adapter_model.safetensors"
        if not weights.is_file() or not weights.stat().st_size:
            raise FileNotFoundError("Missing adapter_model.safetensors")


def adapter_mode(benchmark: str, adapter: Path | None) -> str:
    if adapter is None:
        return "base"
    if benchmark in {"daily_omni", "worldsense"}:
        return "delta"
    return "merge" if benchmark == "omnipro" else "runtime"


def _apply_delta(model, adapter: Path):
    """Fold standard linear LoRA pairs using FP32 math before the BF16 addition."""
    import torch
    from safetensors.torch import load_file

    config = json.loads((adapter / "adapter_config.json").read_bytes())
    unsupported = ("use_dora", "use_rslora", "fan_in_fan_out", "rank_pattern", "alpha_pattern")
    if any(config.get(k) for k in unsupported):
        raise ValueError("This protocol expects uniform linear LoRA. Supply a merged checkpoint.")
    tensors = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
    pairs = {}
    for key, value in tensors.items():
        module, _, suffix = key.removeprefix("base_model.model.").rpartition(".lora_")
        if not module or suffix not in {"A.weight", "B.weight"}:
            raise ValueError("Unexpected adapter tensor. Supply a merged checkpoint.")
        pairs.setdefault(module, {})[suffix[0]] = value
    if not pairs or any(pair.keys() != {"A", "B"} for pair in pairs.values()):
        raise ValueError("Incomplete LoRA pairs")
    scale = float(config["lora_alpha"]) / config["r"]
    with torch.no_grad():
        for name, pair in pairs.items():
            weight = model.get_submodule(name).weight
            delta = (pair["B"].float() @ pair["A"].float()) * scale
            if delta.shape != weight.shape or pair["A"].size(0) != config["r"]:
                raise ValueError(f"Incompatible LoRA dimensions for {name}")
            weight.add_(delta.to(weight))


def load_model(base: Path, adapter: Path | None, mode: str):
    from venus_model.whisper import patch_minicpm_whisper_encoder, patch_transformers_cache_seen_tokens

    validate_weights(base, adapter)
    patch_transformers_cache_seen_tokens()
    model = load_checkpoint(base, init_vision=True)
    patch_minicpm_whisper_encoder(model)
    if mode == "delta":
        _apply_delta(model, adapter)
    elif adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, str(adapter), is_trainable=False, local_files_only=True
        )
        names = [key for key, _ in model.named_parameters()]
        if not any(".lora_" in name for name in names):
            raise RuntimeError("Adapter loaded without LoRA parameters")
        for module in model.peft_config["default"].modules_to_save or []:
            if not any(f".{module}.modules_to_save." in name for name in names):
                raise RuntimeError(f"Missing adapter module {module}")
        if mode == "merge":
            model = model.merge_and_unload()
    return model.eval().cuda()


_MEDIA_KEYS = {field.name for field in fields(MediaProtocol)} | {"decord_threads"}


def _file_key(path):
    if path is None:
        return None
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return resolved, stat.st_ino, stat.st_size, stat.st_mtime_ns


def messages(media: PreparedMedia, prompt: str):
    """Build the user turn and let the checkpoint supply its offline system prompt."""
    if not media.frames:
        raise ValueError("No frames for inference")
    content = []
    if media.has_audio:
        for frame, segment in zip(media.frames, media.audio_segments, strict=True):
            content.extend([frame, segment])
    else:
        content.extend(media.frames)
    content.append(prompt)
    return [{"role": "user", "content": content}]


class Engine:
    def __init__(self, base: Path, adapter: Path | None = None, *, mode="runtime"):
        self.model = load_model(base, adapter, mode)
        self._last_key = None
        self._last_media = None

    def get_media(
        self, video_path, audio_path=None, use_audio=True, *, decord_threads=0, **settings
    ):
        protocol = MediaProtocol(**settings)
        key = (_file_key(video_path), _file_key(audio_path), use_audio, protocol)
        if key != self._last_key:
            self._last_media = prepare_media(
                video_path, audio_path, protocol, use_audio, decord_threads=decord_threads
            )
            self._last_key = key
        return self._last_media

    def generate(self, video_path, prompt, *, audio_path=None, use_audio=True, **settings):
        sampling = {key: settings.pop(key) for key in settings.keys() & _MEDIA_KEYS}
        media = self.get_media(video_path, audio_path, use_audio, **sampling)
        return self.generate_media(media, prompt, **settings)

    def generate_media(
        self,
        media: PreparedMedia,
        prompt: str,
        *,
        max_input_tokens: int = 40960,
        max_new_tokens: int = 32,
        num_beams: int = 3,
        use_tts_template: bool = False,
        merge_audio_from_same_content: bool = False,
        audio_chunk_length: float | None = None,
    ) -> str:
        import torch

        # The same worker can move between benchmarks with different audio settings.
        saved = []
        try:
            if audio_chunk_length is not None:
                base = (
                    self.model.get_base_model()
                    if hasattr(self.model, "peft_config")
                    else self.model
                )
                for module in (base, getattr(base, "model", None)):
                    config = getattr(module, "config", None)
                    if config is not None:
                        saved.append((config, getattr(config, "audio_chunk_length", None)))
                        config.audio_chunk_length = float(audio_chunk_length)
                if not saved:
                    raise RuntimeError("Cannot set audio chunk length on this checkpoint")
            with torch.inference_mode():
                response = self.model.chat(
                    msgs=messages(media, prompt),
                    max_new_tokens=max_new_tokens,
                    max_inp_length=max_input_tokens,
                    do_sample=False,
                    num_beams=num_beams,
                    use_image_id=False,
                    max_slice_nums=1,
                    use_tts_template=use_tts_template,
                    enable_thinking=False,
                    omni_mode=media.has_audio,
                    generate_audio=False,
                    merge_audio_from_same_content=merge_audio_from_same_content,
                )
            return normalize_response(response)
        finally:
            for config, previous in reversed(saved):
                config.audio_chunk_length = previous
