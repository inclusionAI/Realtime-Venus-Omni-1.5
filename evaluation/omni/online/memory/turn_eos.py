"""Close a Memory Duplex chunk immediately after the native turn terminator."""

from functools import wraps
from unittest.mock import patch


def enable_turn_eos_chunk_close(duplex):
    import torch

    native_generate = duplex.streaming_generate

    @wraps(native_generate)
    def generate(*args, **kwargs):
        start = len(duplex.total_ids)
        decoder = duplex.decoder
        native_decode = decoder.decode

        def decode(logits, **options):
            if len(duplex.total_ids) > start and duplex.total_ids[-1] == duplex.turn_eos_token_id:
                return torch.tensor([duplex.chunk_eos_token_id], device=logits.device, dtype=torch.long)
            return native_decode(logits=logits, **options)

        with patch.object(decoder, "decode", decode):
            return native_generate(*args, **kwargs)

    duplex.streaming_generate = generate
