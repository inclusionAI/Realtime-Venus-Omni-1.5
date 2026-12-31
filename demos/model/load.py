"""Load one local merged model, including the matching voice and native streaming code."""

import importlib
import json
import os
from pathlib import Path


def model_root():
    """Fail before importing CUDA libraries if the checkpoint is missing or incomplete."""
    path = os.getenv("REALTIME_VENUS_MODEL_PATH", "").strip()
    if not path:
        raise ValueError("export REALTIME_VENUS_MODEL_PATH=/path/to/Realtime-Venus-Omni-1.5")
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("REALTIME_VENUS_MODEL_PATH must point to a local model directory")
    for name in ("config.json", "model.safetensors.index.json", "tokenizer.json",
                 "assets/reference/HT_ref_audio.wav"):
        if not (root / name).is_file():
            raise ValueError(f"Missing {name} in REALTIME_VENUS_MODEL_PATH")
    if not (root / "assets/token2wav").is_dir():
        raise ValueError("Missing assets/token2wav/ in REALTIME_VENUS_MODEL_PATH")
    try:
        index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = set(index["weight_map"].values())
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError("Invalid model.safetensors.index.json") from None
    if not shards or any(not isinstance(name, str) or not name.endswith(".safetensors")
                         or Path(name).is_absolute() or ".." in Path(name).parts
                         or not (root / name).is_file() for name in shards):
        raise ValueError("Missing or invalid model shards in REALTIME_VENUS_MODEL_PATH")
    return root


def load():
    root = model_root()
    import torch
    import transformers
    from transformers import AutoModel

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU and a compatible PyTorch installation are required")
    voice = root / "assets/reference/HT_ref_audio.wav"
    print("GPU", torch.cuda.get_device_name(0), "transformers", transformers.__version__)
    torch.manual_seed(0)
    model, report = AutoModel.from_pretrained(
        str(root), trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16,
        skip_talker=False, attn_implementation="sdpa", output_loading_info=True,
    )
    print("Loading report", {key: len(values) for key, values in report.items()})
    if any(report.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("The merged checkpoint does not match its model code")
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    if set(model.talker.state_dict()) != {k.split(".", 1)[1] for k in index if k.startswith("talker.")}:
        raise ValueError("Talker tensors differ from the merged checkpoint index")
    print("Talker tensors", len(model.talker.state_dict()))
    model.eval().to("cuda")
    package = type(model).__module__.rpartition(".")[0]
    native = importlib.import_module(package + ".streaming_venus_omni")
    duplex = importlib.import_module(package + ".duplex")
    ids = native.extract_ref_speech_tokens(voice, root / "assets/token2wav")
    if not len(ids):
        raise RuntimeError("The HT reference audio produced no tokens")
    print("HT tokens", len(ids))
    return model, voice, ids, duplex
