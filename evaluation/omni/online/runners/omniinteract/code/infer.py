"""Replay media through an adapter and write compatible inference artifacts."""
from contextlib import redirect_stdout
import json
import os
import time

from protocol import INPUT_RATE, KV_HIGH, KV_LOW, OPENING_LISTEN_S, count_steps, digest, locked, read, save


def split_samples(rows, lanes):
    buckets = [[] for _ in range(lanes)]
    costs = [0.] * lanes
    for row in sorted(rows, key=lambda item: -item["approx_duration"]):
        lane = min(range(lanes), key=costs.__getitem__)
        buckets[lane].append(row)
        costs[lane] += row["approx_duration"]
    return [sorted(bucket, key=lambda row: row["approx_duration"]) for bucket in buckets]


def check_case(case, protocol, model, *, check_wave=False):
    receipt = read(case / ".done")
    if (receipt["protocol"], receipt["model"], receipt["status"]) != (protocol, model, "ok"):
        raise ValueError(f"Incompatible inference receipt in {case}")
    if digest(case / "events.jsonl") != receipt["trace_sha256"]:
        raise ValueError(f"Trace hash mismatch in {case}")
    if check_wave and digest(case / "output.wav") != receipt["wav_sha256"]:
        raise ValueError(f"Playback WAV hash mismatch in {case}")
    return receipt


def transitions(event):
    checks = event.get("kv_checks")
    if checks is None:
        checks = [(event["kv_before"], event["kv_after"], event["kv_dropped_units"])]
    for before, after, dropped in checks:
        valid = dropped > 0 and after <= KV_LOW if before > KV_HIGH else dropped == 0 and before == after
        if not valid:
            raise ValueError(f"Invalid KV transition: {(before, after, dropped)}")
    if not event["kv_prefix"] <= event["kv_after"] <= KV_HIGH:
        raise ValueError(f"Invalid retained KV length: {event['kv_after']}")
    return sum(dropped > 0 for _, _, dropped in checks)


def infer_video(engine, model, row, data, root, scratch, protocol):
    import numpy as np
    from PIL import Image
    import torch
    from media import cache
    from playout import render, write_wave

    name = row["output_name"]
    case = root / name
    with locked(case / ".lock"):
        if (case / ".done").is_file():
            return check_case(case, protocol, model.key, check_wave=True)
        video = data / row["video"]
        media, meta = cache(video, scratch, name, model.step_ms)
        duration = meta["duration"]
        step_ms = model.step_ms
        block = step_ms * INPUT_RATE // 1000
        frames = np.load(media / "frames.npy", mmap_mode="r")
        pcm = np.memmap(media / "audio.s16", dtype="<i2", mode="r")
        chunks, events = [], []
        raw_total = 0
        start = time.monotonic()
        pending = case / "events.pending"
        engine.begin(name)
        try:
            with torch.inference_mode(), open(os.devnull, "w") as quiet, pending.open("w") as trace:
                for i in range(count_steps(duration, step_ms)):
                    end = min((i + 1) * step_ms / 1000, duration)
                    right = min((i + 1) * block, len(pcm), round(end * INPUT_RATE))
                    source = pcm[i * block:right]
                    audio = np.zeros(block, np.float32)
                    audio[:len(source)] = source.astype(np.float32) / 32768
                    fi = meta["plan"][i]
                    frame = Image.fromarray(frames[fi]) if fi >= 0 else None
                    with redirect_stdout(quiet):
                        listen, eot, text, packet, interrupted, extra = engine.step(i, audio, frame)
                    if hasattr(packet, "detach"):
                        packet = packet.detach().float().cpu().numpy()
                    audio_out = np.asarray(packet, np.float32).reshape(-1) if packet is not None else np.zeros(0, np.float32)
                    if not np.isfinite(audio_out).all() or (listen and (len(audio_out) or text)):
                        raise ValueError(f"Invalid output at {name}/{i}")
                    if i < OPENING_LISTEN_S * 1000 // step_ms and not listen:
                        raise ValueError(f"Forced-listen violation at {name}/{i}")
                    wave = (np.clip(audio_out, -1, 1) * 32767).astype("<i2")
                    if len(wave):
                        chunks.append(wave)
                    event = dict(index=i, input_start=i * step_ms / 1000, decision_time=end,
                                 frame_pts=meta["frame_pts"][fi] if fi >= 0 else None, input_samples=len(source),
                                 listen=bool(listen), eot=bool(eot), text=text or "", pcm_samples=len(wave),
                                 raw_start=raw_total, interrupted=bool(interrupted), **extra)
                    if model.window_audit:
                        transitions(event)
                    raw_total += len(wave)
                    events.append(event)
                    trace.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                    if i % 30 == 0:
                        trace.flush()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        finally:
            engine.end()

        raw = np.concatenate(chunks) if chunks else np.zeros(0, dtype="<i2")
        rendered, playout, raw_tx, audible_tx = render(events, raw, step_ms, duration)
        write_wave(case / "alignment_input/output.wav", raw if len(raw) else np.zeros(1, dtype="<i2"))
        write_wave(case / "output.wav", rendered)
        save(case / "alignment_input/wav_transcript.json", raw_tx)
        save(case / "wav_transcript.json", audible_tx)
        save(case / "playout.json", playout)
        pending.replace(case / "events.jsonl")
        record = dict(protocol=protocol, model=model.key, video=str(video), status="ok",
                      duration=duration, shape=meta["size"], steps=len(events),
                      text_steps=sum(bool(e["text"].strip()) for e in events),
                      returned_samples=len(raw), played_samples=len(raw) - playout["dropped"],
                      nonzero_samples=int(np.count_nonzero(rendered)), trace_sha256=digest(case / "events.jsonl"),
                      wav_sha256=digest(case / "output.wav"), seconds=round(time.monotonic() - start, 2))
        save(case / ".done", record)
        return record
