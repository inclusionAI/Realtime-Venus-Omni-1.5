"""OmniMMI visual input clock and protected 16-frame Duplex history."""

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess


def probe(path):
    raw = json.loads(subprocess.check_output([
        str(Path(os.environ["OMNIMMI_BIN"]) / "ffprobe"), "-v", "error", "-show_entries",
        "stream=codec_type,width,height,start_time,duration:stream_side_data=rotation:format=start_time,duration",
        "-of", "json", str(path),
    ]))
    video = next(s for s in raw["streams"] if s["codec_type"] == "video")
    origin = float(raw["format"].get("start_time", 0))
    end = float(video.get("start_time", origin)) - origin + float(video.get("duration") or raw["format"]["duration"])
    width, height = video["width"], video["height"]
    rotation = next((d["rotation"] for d in video.get("side_data_list", []) if "rotation" in d), 0)
    if abs(rotation) % 180 == 90:
        width, height = height, width
    if not math.isfinite(end) or round(end * 1000) <= 0:
        raise ValueError(f"Invalid video duration for {path}")
    return dict(width=width, height=height, duration_ms=round(end * 1000),
                has_audio=any(s["codec_type"] == "audio" for s in raw["streams"]))


@contextmanager
def frames(path, info, ms):
    """Sample the last available frame at each tick, including the final partial step."""
    from PIL import Image

    count = math.ceil(info["duration_ms"] / ms)
    size = info["width"], info["height"]
    length = 3 * size[0] * size[1]
    command = [
        str(Path(os.environ["OMNIMMI_BIN"]) / "ffmpeg"), "-nostdin", "-loglevel", "error",
        "-xerror", "-threads", "1", "-i", str(path), "-map", "0:v:0", "-filter_threads", "1",
        "-vf", f"tpad=stop_mode=clone:stop_duration=1,fps={1000 // ms}:start_time=0:round=up",
        "-frames:v", str(count), "-an", "-pix_fmt", "rgb24", "-threads", "1", "-f", "rawvideo", "pipe:1",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        def stream():
            for index in range(count):
                data = process.stdout.read(length)
                if len(data) != length:
                    raise RuntimeError(f"Missing frame {index} in {path}")
                yield Image.frombytes("RGB", size, data)
            if process.wait():
                raise RuntimeError(f"Video decoding failed for {path}")

        try:
            yield stream()
        finally:
            if process.poll() is None:
                process.terminate()


class VisualReplay:
    """One visual unit per tick. Keep the initial question when its frame expires."""

    def __init__(self, duplex, prompt, max_frames):
        self.duplex = duplex
        duplex.model.audio_past_key_values = None
        if duplex.prepare(prefix_system_prompt=prompt) != f"<|im_start|>system\n{prompt}<|im_end|>":
            raise RuntimeError("System prompt installation failed")
        self.decoder = decoder = duplex.decoder
        cfg = decoder._window_config
        if (not decoder._window_enabled or cfg.sliding_window_mode != "basic"
                or (cfg.basic_window_high_tokens, cfg.basic_window_low_tokens) != (8000, 6000)
                or decoder._unit_history or decoder.get_cache_length() != decoder._system_preserve_length):
            raise RuntimeError("Expected a fresh 8000/6000-token Duplex window")
        self.max_frames = max_frames
        self.generated = []
        self.question_span = None
        self.partial = []
        self.original_drop = decoder._drop_next_unit
        decoder._drop_next_unit = self.drop

    def close(self):
        self.decoder._drop_next_unit = self.original_drop

    def drop(self, count=None):
        """Compact the system prefix, question and surviving frames in a single RoPE update."""
        decoder = self.decoder
        total = decoder.get_cache_length()
        prefix = decoder._system_preserve_length
        keep = [(0, prefix)]
        if self.question_span:
            keep.append(self.question_span)
        preserved = sum(b - a for a, b in keep)
        low = decoder._window_config.basic_window_low_tokens
        tail = prefix
        # The 16-frame cap retires one frame. A native token eviction instead
        # retires enough whole units to reach the decoder's low watermark.
        for removed, unit in enumerate(decoder._unit_history[:len(self.generated)], 1):
            tail += unit["length"]
            if removed == count or (count is None and total - tail + preserved <= low):
                break
        else:
            raise RuntimeError("Cannot retire enough visual units")
        if tail < keep[-1][1]:
            raise RuntimeError("Question lies outside the first unit")
        cache, offset = None, 0
        for start, end in [*keep, (tail, total)]:
            if start == end:
                continue
            part = decoder._slice_cache(start, end, clone=True)
            if start != offset:
                part = decoder._reindex_rope_for_cache(part, start, offset, end - start)
            cache = decoder._concat_caches(cache, part)
            offset += end - start
        decoder.cache = cache
        decoder._system_preserve_length = preserved
        decoder._position_offset = 0
        self.question_span = None
        del decoder._unit_history[:removed]
        del decoder.generated_tokens[:sum(n for n, _ in self.generated[:removed])]
        del decoder.generated_special_tokens[:sum(n for _, n in self.generated[:removed])]
        del self.generated[:removed]
        decoder._total_dropped_units += removed - 1
        return True

    def step(self, image, question):
        d, decoder = self.duplex, self.decoder
        if bool(question) != (not self.generated):
            raise ValueError("OmniMMI requires one question on the first visual frame")
        if len(self.generated) == self.max_frames:
            self.drop(1)
        state = d.streaming_prefill(frame_list=[image], audio_waveform=None,
                                    text_list=[question] if question else None,
                                    max_slice_nums=1, batch_vision_feed=True)
        if not state["success"] or d.pending_logits is None:
            raise RuntimeError("Missing native decision logits")
        if question:
            tokens = d.tokenizer.encode(question, add_special_tokens=False)
            if not tokens or d._current_unit_prefill_tokens[-len(tokens):] != tokens:
                raise ValueError("Question must end the first visual prefill")
            end = decoder.get_cache_length()
            self.question_span = (end - len(tokens), end)
        first = len(d.total_ids)
        result = d.streaming_generate(max_new_speak_tokens_per_chunk=128, decode_mode="greedy", listen_prob_scale=1.0)
        ids = list(d.total_ids[first:])
        action = result.get("action") or ("listen" if result["is_listen"] else "speak")
        if action == "delegate":
            decoder.enforce_window()
        length = decoder._system_preserve_length + sum(u["length"] for u in decoder._unit_history)
        if (decoder._pending_unit_id is not None or len(decoder._unit_history) != len(self.generated) + 1
                or decoder.get_cache_length() != length):
            raise RuntimeError("Visual clock and native decoder history disagree")
        self.generated.append((len(decoder.generated_tokens) - sum(n for n, _ in self.generated),
                               len(decoder.generated_special_tokens) - sum(n for _, n in self.generated)))
        text, ended = [], False
        for token in ids if action != "delegate" else ():
            if token in d.turn_terminator_token_ids:
                ended = True
                self.partial.clear()
            elif (not result["is_listen"] and token != d.speak_token_id
                  and token not in d.decoder._all_special_ids and token not in d.tokenizer.all_special_ids):
                self.partial.append(token)
                piece = d.tokenizer.decode(self.partial, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                if piece and not piece.endswith("\ufffd"):
                    text.append(piece)
                    self.partial.clear()
        d.total_hidden.clear()
        return dict(frames=len(self.generated), action=action, ids=ids, text="".join(text), end=ended)
