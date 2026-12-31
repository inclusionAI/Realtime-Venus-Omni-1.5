import sys
import types

import torch
from transformers.cache_utils import Cache


def patch_transformers_cache_seen_tokens():
    """Restore the cache attribute expected by MiniCPM-o remote generation code.

    MiniCPM-o accesses ``past_key_values.seen_tokens``.  Transformers 4.57
    removed that attribute from DynamicCache; ``get_seq_length()`` is its
    supported replacement.  The property keeps old and new cache APIs working.
    """
    if hasattr(Cache, "seen_tokens"):
        return

    Cache.seen_tokens = property(lambda cache: cache.get_seq_length())
    print("Patched Transformers Cache.seen_tokens compatibility for MiniCPM generation.")


def patch_minicpm_whisper_encoder(model):
    """Bridge MiniCPM-o remote code to Transformers >= 4.57 WhisperAttention.

    MiniCPM-o's bundled encoder expects ``self_attn`` to return
    ``(hidden_states, attn_weights, past_key_values)``.  Transformers 4.57's
    WhisperAttention returns only ``(hidden_states, attn_weights)`` and updates
    a passed cache in place.  Normalize both APIs without editing the shared
    Hugging Face cache or the model checkpoint directory.
    """
    encoder = getattr(model, "apm", None)
    layers = getattr(encoder, "layers", None)
    if layers is None:
        raise RuntimeError("MiniCPM-o audio encoder (`model.apm.layers`) was not initialized")

    patched = 0
    for layer in layers:
        if getattr(layer, "_minicpm_whisper_return_patch", False):
            continue

        def forward(
            self,
            hidden_states,
            attention_mask,
            layer_head_mask,
            output_attentions=False,
            past_key_values=None,
            use_cache=False,
        ):
            residual = hidden_states
            hidden_states = self.self_attn_layer_norm(hidden_states)
            attn_outputs = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                layer_head_mask=layer_head_mask,
                output_attentions=output_attentions,
                past_key_values=past_key_values,
            )
            if len(attn_outputs) == 2:
                hidden_states, attn_weights = attn_outputs
                returned_cache = past_key_values
            elif len(attn_outputs) == 3:
                hidden_states, attn_weights, returned_cache = attn_outputs
            else:
                raise RuntimeError(
                    "Unexpected WhisperAttention output length: "
                    f"{len(attn_outputs)} (expected 2 or 3)"
                )

            hidden_states = torch.nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.final_layer_norm(hidden_states)
            hidden_states = self.activation_fn(self.fc1(hidden_states))
            hidden_states = torch.nn.functional.dropout(
                hidden_states, p=self.activation_dropout, training=self.training
            )
            hidden_states = self.fc2(hidden_states)
            hidden_states = torch.nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
            hidden_states = residual + hidden_states

            if hidden_states.dtype == torch.float16 and (
                torch.isinf(hidden_states).any() or torch.isnan(hidden_states).any()
            ):
                clamp_value = torch.finfo(hidden_states.dtype).max - 1000
                hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

            outputs = (hidden_states,)
            if output_attentions:
                outputs += (attn_weights,)
            if use_cache:
                outputs += (returned_cache,)
            return outputs

        layer.forward = types.MethodType(forward, layer)
        layer._minicpm_whisper_return_patch = True
        patched += 1

    if patched:
        print(f"Patched {patched} MiniCPM Whisper audio encoder layers for Transformers compatibility.")


def adapt_audio_cache(encoder):
    """Keep the reference checkpoint's Whisper cache interface on Transformers 4.57.1."""
    from transformers.cache_utils import EncoderDecoderCache
    from transformers.models.whisper.modeling_whisper import WhisperAttention

    class AudioCache(EncoderDecoderCache):
        def __init__(self, self_attention, cross_attention):
            super().__init__(self_attention, cross_attention)
            self_attention.get_usable_length = lambda new_length, layer_idx=0: self_attention.get_seq_length(layer_idx)

        def __getitem__(self, layer_idx):
            return self.self_attention_cache[layer_idx]

    def attention_call(forward):
        def call(*, past_key_value, **kwargs):
            output, attention = forward(past_key_values=past_key_value, **kwargs)
            return output, attention, past_key_value
        return call

    sys.modules[type(encoder).__module__].EncoderDecoderCache = AudioCache
    for layer in encoder.layers:
        if not isinstance(layer.self_attn, WhisperAttention):
            raise TypeError("Unexpected acoustic self-attention implementation")
        layer.self_attn.forward = attention_call(layer.self_attn.forward)
