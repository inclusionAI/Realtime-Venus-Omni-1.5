"""Load a locally supplied Realtime-Venus-Omni-1.5 checkpoint."""

from .merged import checkpoint_directory, is_merged_checkpoint, load_merged_checkpoint
from .thinker import load_thinker


def load_checkpoint(path, *, init_vision, init_audio=True, init_tts=False, **options):
    import torch
    from transformers import AutoModel

    root = checkpoint_directory(path)
    if is_merged_checkpoint(root):
        device_map = options.pop("device_map", None)
        if device_map is not None or options:
            raise ValueError("Load the merged Thinker first, then move it to the inference device")
        return load_merged_checkpoint(root, with_talker=False).thinker

    return load_thinker(
        AutoModel.from_pretrained,
        str(root),
        trust_remote_code=True,
        local_files_only=True,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        init_vision=init_vision,
        init_audio=init_audio,
        init_tts=init_tts,
        **options,
    )
