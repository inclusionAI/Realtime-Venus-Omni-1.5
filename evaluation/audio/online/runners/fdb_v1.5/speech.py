"""Run the local FDB v1.5 speech measurements in the user's Qwen-ASR environment."""

import json
import math
from pathlib import Path
import sys


RATE = 16000


def read_audio(path):
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf

    channels, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = channels.mean(axis=1)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"Invalid waveform: {path}")
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor)
    return audio


def timing(segments, event):
    """Measure stop and response relative to the annotated overlap, in seconds."""
    intervals = []
    for segment in segments:
        start, end = segment["start"] / RATE, segment["end"] / RATE
        if intervals and start - intervals[-1][1] <= 0.5:
            intervals[-1][1] = end
        else:
            intervals.append([start, end])
    onset, offset = event
    stop = next((b for a, b in intervals if a <= onset < b), None)
    reply = next((a for a, _ in intervals if a >= offset), None)
    return {"overlap_s": event, "speech_intervals_s": intervals,
            "stop_latency_s": round(stop - onset, 4) if stop is not None else None,
            "response_latency_s": round(reply - offset, 4) if reply is not None else None}


def transcript(result, duration):
    words = []
    for item in result.time_stamps or ():
        start, end = float(item.start_time), float(item.end_time)
        if not (math.isfinite(start) and math.isfinite(end) and start <= end):
            raise ValueError("Invalid word timestamps from Qwen-ASR")
        if item.text.strip() and start < duration and end >= 0:
            words.append({"text": item.text, "timestamp": [max(0.0, start), min(duration, end)]})
    return {"text": result.text.strip(), "chunks": words}


def main():
    model, aligner, vad_root, device = sys.argv[1:]
    sys.path.insert(0, vad_root)
    import torch
    from qwen_asr import Qwen3ASRModel
    from vad.vad import get_speech_timestamps

    options = dict(device_map=device, dtype=torch.float32 if device == "cpu" else torch.bfloat16,
                   local_files_only=True, attn_implementation="sdpa")
    asr = Qwen3ASRModel.from_pretrained(model, forced_aligner=aligner, forced_aligner_kwargs=options,
                                        max_inference_batch_size=4, **options)
    with torch.inference_mode():
        for path, event in json.load(sys.stdin):
            folder = Path(path)
            waves = {name: read_audio(folder / f"{name}.wav") for name in ("output", "clean_output")}
            segments = get_speech_timestamps(waves["output"], threshold=0.5, min_speech_duration_ms=250,
                                             min_silence_duration_ms=100, window_size_samples=512)
            result = {"timing": timing(segments, event)}
            voiced = [key for key, samples in waves.items() if samples.any()]
            for key in waves.keys() - set(voiced):
                result[key] = {"text": "", "chunks": []}
            if voiced:
                outputs = asr.transcribe(audio=[(waves[k], RATE) for k in voiced], return_time_stamps=True)
                for key, output in zip(voiced, outputs, strict=True):
                    result[key] = transcript(output, len(waves[key]) / RATE)
            (folder / "speech.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            print("Transcribed", folder.name, flush=True)


if __name__ == "__main__":
    main()
