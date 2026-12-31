"""Validated MiniCPM-o 4.5 base/PEFT loading for evaluation runners."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
import numpy as np
from PIL import Image
from transformers import AutoModel


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_provenance(adapter_path: str | Path | None) -> dict[str, Any] | None:
    if adapter_path is None:
        return None
    path = Path(adapter_path)
    config_path = path / "adapter_config.json"
    weights_path = path / "adapter_model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"incomplete PEFT adapter: config={config_path} weights={weights_path}"
        )
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    config_sha256 = sha256_file(config_path)
    manifest_value = os.environ.get("OMNI_ADAPTER_PROVENANCE_MANIFEST")
    if manifest_value:
        manifest_path = Path(manifest_value)
        with manifest_path.open(encoding="utf-8") as handle:
            cached = json.load(handle)
        if (
            cached.get("adapter_path") != str(path)
            or cached.get("adapter_config_sha256") != config_sha256
            or cached.get("adapter_model_bytes") != weights_path.stat().st_size
            or not cached.get("adapter_model_sha256")
        ):
            raise RuntimeError(
                f"stale adapter provenance manifest: {manifest_path}"
            )
        return cached
    return {
        "adapter_path": str(path),
        "adapter_config_sha256": config_sha256,
        "adapter_model_sha256": sha256_file(weights_path),
        "adapter_model_bytes": weights_path.stat().st_size,
        "peft_type": config.get("peft_type"),
        "peft_version": config.get("peft_version"),
        "base_model_name_or_path": config.get("base_model_name_or_path"),
        "rank": config.get("r"),
        "lora_alpha": config.get("lora_alpha"),
        "modules_to_save": config.get("modules_to_save"),
    }


def _matched_eval_input_audit(target, messages, kwargs, config):
    """Hash chat text and record image, audio and sample counts before expansion."""
    text_fields = []
    system_text = []
    system_content_types = []
    content_types = []
    image_count = 0
    audio_array_count = 0
    audio_samples_total = 0
    audio_ndims = []
    for message_index, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content", [])
        parts = content if isinstance(content, (list, tuple)) else [content]
        types = []
        for part_index, part in enumerate(parts):
            types.append(type(part).__name__)
            if isinstance(part, str):
                text_fields.append({"message_index": message_index, "part_index": part_index,
                                    "role": role, "text": part})
                if role == "system":
                    system_text.append(part)
            elif isinstance(part, Image.Image):
                image_count += 1
            elif isinstance(part, np.ndarray):
                # Native chat audio is a one-dimensional waveform. Count all
                # supplied array elements explicitly rather than guessing time.
                audio_array_count += 1
                audio_samples_total += int(part.size)
                audio_ndims.append(int(part.ndim))
            elif isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text", "")
                text_fields.append({"message_index": message_index, "part_index": part_index,
                                    "role": role, "text": text})
                if role == "system":
                    system_text.append(text)
        content_types.append(types)
        if role == "system":
            system_content_types.append(types)
    encode = lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True,
                                      separators=(",", ":")).encode("utf-8")
    present = any(message.get("role") == "system" for message in messages)
    return {
        "stage": "before_original_chat",
        "policy": config["system_policy"], "role": config["role"],
        "omni_mode": bool(kwargs.get("omni_mode", False)),
        "omni_mode_argument_present": "omni_mode" in kwargs,
        "system_role_present": present,
        "system_role_count": len(system_content_types),
        "system_text_sha256": hashlib.sha256("".join(system_text).encode()).hexdigest() if present else None,
        "system_content_types": system_content_types,
        "system_text_fields_sha256": hashlib.sha256(encode(system_text)).hexdigest() if present else None,
        "system_text_lengths": [len(text) for text in system_text],
        "message_roles": [message.get("role") for message in messages],
        "message_content_types": content_types,
        "text_fields_count": len(text_fields),
        "text_fields_sha256": hashlib.sha256(encode(text_fields)).hexdigest(),
        "text_fingerprint_scope": "native string fields before model multimodal/tokenizer expansion; not final token IDs",
        "model_class": type(target).__name__,
        "num_beams": kwargs["num_beams"],
        "repetition_penalty": kwargs["repetition_penalty"],
        "do_sample": kwargs["do_sample"],
        "image_count": image_count,
        "audio_array_count": audio_array_count,
        "audio_samples_total": audio_samples_total,
        "audio_ndims": audio_ndims,
        "merge_audio_from_same_content": kwargs.get("merge_audio_from_same_content"),
        "generate_audio": kwargs.get("generate_audio"),
        "default_omni_system_suppressed": bool(getattr(target, "_rtv1_default_omni_system_suppressed", False)),
    }


def _matched_eval_default_system_guard(target, policy):
    """Suppress public-model default insertion only on a no_system instance.

    The original bound method and whether it was an instance attribute are kept
    so switching away from no_system restores the pre-hook attribute behavior.
    No class/global tokenizer/model code is changed.
    """
    if not hasattr(target, "_rtv1_default_omni_system_original"):
        original = getattr(target, "_with_default_omni_system", None)
        if original is None:
            target._rtv1_default_omni_system_suppressed = False
            return
        target._rtv1_default_omni_system_original = original
        target._rtv1_default_omni_system_had_instance_attr = "_with_default_omni_system" in vars(target)
        def bypass(msgs, generate_audio):
            return msgs
        target._rtv1_default_omni_system_bypass = bypass
    original = target._rtv1_default_omni_system_original
    bypass = target._rtv1_default_omni_system_bypass
    current = getattr(target, "_with_default_omni_system", None)
    if current is not bypass and current != original:
        raise RuntimeError("Model default-system hook changed after matched-evaluation setup")
    if policy == "no_system":
        target._with_default_omni_system = bypass
        target._rtv1_default_omni_system_suppressed = True
    else:
        if current is bypass:
            if target._rtv1_default_omni_system_had_instance_attr:
                target._with_default_omni_system = original
            else:
                delattr(target, "_with_default_omni_system")
        target._rtv1_default_omni_system_suppressed = False


def apply_matched_eval_chat(model):
    role = os.environ.get("RTV1_ALIGNMENT_ROLE")
    if role not in {"v1", "current"}:
        return
    policy = os.environ.get("RTV1_ALIGNMENT_SYSTEM_POLICY", "helpful")
    if policy not in {"helpful", "delegate_recipe", "no_system"}:
        raise ValueError("Unknown RTV1_ALIGNMENT_SYSTEM_POLICY: " + policy)
    target = model.get_base_model() if hasattr(model, "get_base_model") else model
    config = {"role": role, "system_policy": policy,
              "num_beams": int(os.environ.get("RTV1_ALIGNMENT_BEAMS", "3")),
              "repetition_penalty": float(os.environ.get("RTV1_ALIGNMENT_REPETITION_PENALTY", "1.2"))}
    existing = getattr(target, "_rtv1_matched_eval_chat_wrapper", None)
    if existing is not None and target.chat is not existing:
        raise RuntimeError("Model chat hook changed after matched-evaluation wrapping")
    _matched_eval_default_system_guard(target, policy)
    if existing is None:
        original = target.chat
        target._rtv1_matched_eval_original_chat = original

        def matched_chat(*args, **kwargs):
            if args or not isinstance(kwargs.get("msgs"), list):
                raise RuntimeError("Matched evaluation requires explicit msgs keyword")
            active = target._rtv1_matched_eval_chat_config
            messages = [dict(message) for message in kwargs["msgs"]]
            _matched_eval_default_system_guard(target, active["system_policy"])
            if active["system_policy"] in {"delegate_recipe", "no_system"}:
                messages = [message for message in messages if message.get("role") != "system"]
                if active["system_policy"] == "delegate_recipe" and kwargs.get("omni_mode", False):
                    # Presence of the role, even with empty text, prevents the
                    # public model's _with_default_omni_system from inserting
                    # its default helpful system. Keep omni_mode unchanged.
                    messages.insert(0, {"role": "system", "content": [""]})
            else:
                system = {"role": "system", "content": ["You are a helpful assistant."]}
                if messages and messages[0].get("role") == "system":
                    messages[0] = system
                else:
                    messages.insert(0, system)
                # Preserve the pre-existing helpful-policy behavior.
                kwargs["generate_audio"] = False
            kwargs.update(msgs=messages, do_sample=False, num_beams=active["num_beams"],
                          repetition_penalty=active["repetition_penalty"], enable_thinking=False)
            audit = _matched_eval_input_audit(target, messages, kwargs, active)
            target._rtv1_alignment_last_chat_audit = audit
            target._rtv1_alignment_chat_audit = audit
            print("MATCHED_EVAL_INPUT_AUDIT " + json.dumps(audit, ensure_ascii=False, sort_keys=True), flush=True)
            return original(**kwargs)

        target._rtv1_matched_eval_chat_wrapper = matched_chat
        target.chat = matched_chat
    previous = getattr(target, "_rtv1_matched_eval_chat_config", None)
    target._rtv1_matched_eval_chat_config = config
    if previous != config:
        print("MATCHED_EVAL_PROTOCOL " + json.dumps({**config, "model_class": type(target).__name__,
              "system_prompt": "You are a helpful assistant." if policy == "helpful" else None,
              "system_rule": {"delegate_recipe": "explicit empty system for omni, no system for vision",
                              "no_system": "no system; suppress public-model default insertion on this instance",
                              "helpful": "You are a helpful assistant."}[policy],
              "default_omni_system_suppressed": bool(getattr(target, "_rtv1_default_omni_system_suppressed", False)),
              "do_sample": False}, sort_keys=True), flush=True)


def load_minicpmo45(
    model_path: str | Path,
    adapter_path: str | Path | None = None,
    *,
    init_audio: bool,
    init_tts: bool = False,
    audio_chunk_length: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load the base checkpoint and optionally inject a validated PEFT adapter."""
    load_options = {}
    if audio_chunk_length is not None:
        load_options["audio_chunk_length"] = float(audio_chunk_length)
    model = AutoModel.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        init_vision=True,
        init_audio=init_audio,
        init_tts=init_tts,
        **load_options,
    )
    runtime: dict[str, Any] = {
        "adapter_enabled": False,
        "adapter_path": None,
        "lora_parameter_tensors": 0,
        "modules_to_save_parameter_tensors": 0,
        "init_audio": bool(init_audio),
        "init_tts": bool(init_tts),
    }
    if adapter_path is not None:
        provenance = adapter_provenance(adapter_path)
        assert provenance is not None
        try:
            import peft
            from peft import PeftModel
        except ImportError as exc:
            raise RuntimeError(
                "Install the evaluation requirements to load a PEFT adapter."
            ) from exc

        expected_version = provenance.get("peft_version")
        if expected_version and peft.__version__ != expected_version:
            raise RuntimeError(
                f"PEFT version mismatch checkpoint={expected_version} "
                f"runtime={peft.__version__}"
            )
        model = PeftModel.from_pretrained(
            model,
            str(adapter_path),
            is_trainable=False,
        )
        names = [name for name, _ in model.named_parameters()]
        module_names = [name for name, _ in model.named_modules()]
        lora_names = [name for name in names if ".lora_" in name]
        modules_to_save_names = [
            name for name in names if ".modules_to_save." in name
        ]
        if not lora_names:
            raise RuntimeError("PEFT loaded without any LoRA parameter tensors")
        declared_modules = provenance.get("modules_to_save") or []
        expected_modules = [
            module
            for module in declared_modules
            if init_audio or not module.startswith("audio_")
        ]
        skipped_modules = [
            module for module in declared_modules if module not in expected_modules
        ]
        missing_modules = [
            module
            for module in expected_modules
            if not any(
                name == module
                or name.endswith("." + module)
                or f".{module}." in name
                for name in module_names
            )
        ]
        if missing_modules:
            raise RuntimeError(
                "PEFT modules_to_save were not injected: "
                + ", ".join(missing_modules)
            )
        runtime = {
            "adapter_enabled": True,
            "adapter_path": str(adapter_path),
            "peft_runtime_version": peft.__version__,
            "active_adapters": list(model.active_adapters),
            "lora_parameter_tensors": len(lora_names),
            "modules_to_save_parameter_tensors": len(modules_to_save_names),
            "validated_modules_to_save": list(expected_modules),
            "intentionally_uninitialized_modules_to_save": skipped_modules,
            "init_audio": bool(init_audio),
            "init_tts": bool(init_tts),
        }

    runtime["audio_chunk_length"] = getattr(model.config, "audio_chunk_length", None)
    model = model.eval().cuda()
    print(
        "MINICPM_MODEL_RUNTIME "
        + json.dumps(runtime, ensure_ascii=False, sort_keys=True),
        flush=True,
    )
    apply_matched_eval_chat(model)
    return model, runtime
