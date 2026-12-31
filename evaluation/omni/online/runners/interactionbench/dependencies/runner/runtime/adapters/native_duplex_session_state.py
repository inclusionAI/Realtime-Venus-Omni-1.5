"""Reset native streaming audio state between independent samples."""

def reset_audio_encoder_session(duplex):
    model = duplex.model
    if not hasattr(model, "audio_past_key_values"):
        raise RuntimeError("Underlying duplex model has no audio cache field")
    cache = model.audio_past_key_values
    before = int(cache[0][0].shape[2]) if cache is not None else 0
    model.audio_past_key_values = None
    if model.audio_past_key_values is not None:
        raise RuntimeError("Audio cache reset failed")
    return {"audio_cache_before_reset": before, "audio_cache_after_reset": 0}
