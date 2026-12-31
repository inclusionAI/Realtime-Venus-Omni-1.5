"""Stream text and speech from one Realtime-Venus-Omni-1.5 checkpoint in 500 ms chunks."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = Path(os.getenv("REALTIME_VENUS_MODEL_PATH", HERE.parents[1] / "weights" / "model"))


def configure_runtime():
    """Keep library caches and temporary media beside the merged package."""
    sys.dont_write_bytecode = True
    # Isolate dynamic tokenizer imports during concurrent first runs on FUSE.
    cache_root = Path(os.getenv("VENUS_RUNTIME_DIR", HERE))
    os.environ["HF_MODULES_CACHE"] = str(cache_root / "cache" / "modules" / str(os.getpid()))
    for key, path in {"TMPDIR": "tmp", "HF_HOME": "cache/hf", "TORCH_HOME": "cache/torch",
                      "XDG_CACHE_HOME": "cache", "NUMBA_CACHE_DIR": "cache/numba"}.items():
        (cache_root / path).mkdir(exist_ok=True, parents=True)
        os.environ[key] = str(cache_root / path)
    os.environ.update(USE_TF="0", USE_TORCH="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.setdefault("OMP_NUM_THREADS","4")
    # Avoid macOS audio library probes on Linux object-store mounts.
    if sys.platform.startswith("linux"):
        import ctypes.util
        find = ctypes.util.find_library
        ctypes.util.find_library = lambda name: None if name in ("AudioToolbox", "CoreFoundation", "CoreAudio") else find(name)



configure_runtime()



def _render_turn_audio(marks, pcm, events):
    """Place complete turns on the 500 ms grid and record their actual WAV offsets."""
    import numpy as np

    rate = 24000
    step = rate // 2
    # close_turn increments the turn counter before emitting the closing event.
    stops = {e["turn"] - 1: e["chunk"] * step for e in events
             if e.get("closed_by") == "interrupt"}
    # The model records every turn, but only stores nonempty PCM buffers.
    voiced = (m for m in marks if m["audio_s"] > 0)
    parts, playback = [], []
    cursor = 0
    for mark, samples in zip(voiced, pcm, strict=True):
        turn = mark["turn"]
        if len(samples) != round(mark["audio_s"] * rate):
            raise ValueError(f"PCM length does not match turn {turn}")
        start = max(cursor, mark["start_chunk"] * step)
        if mark["closed_by"] == "interrupt":
            # Do not play queued samples past the interrupt chunk boundary.
            samples = samples[:max(0, stops[turn] - start)]
        if not len(samples):
            continue
        if start > cursor:
            parts.append(np.zeros(start - cursor, dtype=np.int16))
        parts.append(samples)
        cursor = start + len(samples)
        playback.append({"turn": turn, "closed_by": mark["closed_by"],
                         "start_s": start / rate, "end_s": cursor / rate})
    timeline = np.concatenate(parts) if parts else np.empty(0, dtype=np.int16)
    return timeline, playback


def replay_loop(args, mode, model, outdir, ref_tokens=None, on_delegate=None):
    import numpy as np
    import torch
    from importlib import import_module
    package = type(model).__module__.rpartition(".")[0]
    common = import_module(package + ".duplex")
    _write_wav_oneshot = import_module(package + ".streaming_venus_omni")._write_wav_oneshot
    video = mode in common.VIDEO_MODES and args.input.suffix.lower() not in {".wav", ".flac", ".ogg"}
    if mode == "omni" and not video and not args.text:
        raise SystemExit("omni 需要视频; 无声视频请配 --text")
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix="venus-e2e-frames-") as tdir:
        wav, frames = common.read_media(args.input, video, Path(tdir),
                                        allow_silent_video=bool(args.text))
        n_input = max(math.ceil(len(wav) / common.UNIT), len(frames))
        if args.text and not 0 <= args.text_at < n_input:
            raise SystemExit("--text-at 不在输入范围内")
        background = common.read_audio(args.tail_audio) if args.tail_audio else None
        silence = np.zeros(common.UNIT, dtype=np.float32)
        torch.manual_seed(args.seed)
        outdir.mkdir(parents=True, exist_ok=True)
        events, calls, speech = [], [], []
        receipt_at = receipt_request_id = None
        with open(outdir / "thinker_raw.jsonl", "w", encoding="utf-8") as raw_log, \
                open(outdir / "harness_events.jsonl", "w", encoding="utf-8") as event_log, \
                open(outdir / "chunks.jsonl", "w", encoding="utf-8", buffering=1) as trace, \
                torch.inference_mode():
            keys = ("ref_wav", "ref_token_file", "ref_audio", "max_ref_tokens",
                    "tokens_per_chunk", "first_chunk_budget", "max_tail_tokens", "temperature",
                    "repetition_penalty", "top_p", "top_k", "min_p", "hidden_scale", "add_hidden",
                    "chunk_eos_stop", "chunk_eos_floor", "vocoder_chunk_size", "fp16_token2wav",
                    "verify", "skip_talker", "seed")
            session = model.prepare(mode=mode, system_prompt=args.system_prompt,
                    raw_log=raw_log, event_log=event_log, on_delegate=on_delegate,
                    outdir=outdir, ref_tokens=ref_tokens, **{k:vars(args)[k] for k in keys})
            state = session.state
            for index in range(n_input + math.ceil(args.tail_seconds * 2)):
                tail = index >= n_input
                if tail and background is not None:
                    offset = (index - n_input) * common.UNIT
                    audio = np.take(background, np.arange(offset, offset + common.UNIT),
                                    mode="wrap")
                else:
                    audio = wav[index * common.UNIT:(index + 1) * common.UNIT] \
                        if index * common.UNIT < len(wav) else silence
                    audio = np.pad(audio, (0, common.UNIT - len(audio)))
                text_input = args.text if args.text and index == args.text_at else None
                if index == receipt_at:
                    text_input = f"<backend>{args.receipt}</backend>"
                model.streaming_prefill(audio, common.as_frame(frames, index), text_input,
                                        receipt_request_id if index == receipt_at else None)
                chunk = model.streaming_generate()
                result, ready, ext = chunk.result, chunk.calls, chunk.extra
                kv_in, kv_out = chunk.kv_in, chunk.kv_out
                is_delegate = bool(result.get("is_delegate"))
                call_text = result.get("delegate_text", "") if is_delegate else None
                text = result.get("text", "") if not result.get("is_listen") else ""
                if text:
                    speech.append(text)
                if is_delegate:
                    try:
                        call = common.parse_call(call_text)
                    except (TypeError, ValueError):
                        call = None
                    calls.append({"chunk": index, "raw": call_text, "call": call})
                    if call and ready and args.receipt and receipt_at is None:
                        receipt_at = index + args.receipt_delay_chunks
                        receipt_request_id = ready[0]["request_id"]
                event = {
                    "chunk": index, "t_start_s": index / 2, "t_end_s": (index + 1) / 2,
                    "tail": tail,
                    "kind": "delegate" if is_delegate else
                            "listen" if result.get("is_listen") else "speak",
                    "text": text, "delegate": call_text,
                    "backend_received": index == receipt_at,
                    "input_frame": bool(frames),
                    "whisper_kv_in": kv_in, "whisper_kv_out": kv_out,
                    "end_of_turn": bool(result.get("end_of_turn")),
                    **ext,
                }
                trace.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                events.append(event)
                if text or is_delegate:
                    print(json.dumps(event, ensure_ascii=False), flush=True)
            model.finish_session()
        timeline, playback = _render_turn_audio(state["turn_marks"], state["pcm"], events)
        if state["pcm"]:
            _write_wav_oneshot(outdir / "assistant.wav", timeline)
        for span in playback:
            print(f"[turn] turn={span['turn']} start={span['start_s']:.3f}s "
                  f"closed_by={span['closed_by']} audio={span['end_s'] - span['start_s']:.3f}s",
                  flush=True)
        (outdir / "transcript.txt").write_text(
            common.join_speech(speech) + "\n", encoding="utf-8")
        result = {
            "profile": mode, "chunk_ms": 500, "input_chunks": n_input,
            "chunks": len(events), "speech": common.join_speech(speech),
            "delegates": calls, "turns": state["turn"],
            "talker_speech_tokens": state["tokens"],
            "pad_units": state["pad_units"],
            "audio_seconds": sum(len(p) for p in state["pcm"]) / 24000.0,
            "timeline_seconds": len(timeline) / 24000.0,
            "playback": playback,
            "turn_marks": state["turn_marks"],
            "whisper_kv_reused": any(row["whisper_kv_in"] > 0 for row in events[1:]),
            "model": str(args.model), "talker_ckpt": str(args.model / "model.safetensors.index.json"),
            "add_hidden": bool(args.add_hidden), "hidden_scale": args.hidden_scale,
            "tokens_per_chunk": args.tokens_per_chunk,
            "first_chunk_budget": args.first_chunk_budget,
            "seed": args.seed,
        }
        (outdir / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return result, state, speech


def build_argparser():
    ap = argparse.ArgumentParser(description="Stream text and speech with Realtime-Venus-Omni-1.5")
    # 输入与会话设置
    ap.add_argument("--system-prompt", default=None)
    ap.add_argument("--mode", choices=["omni", "audio", "fdbv3", "pa"], default="audio")
    ap.add_argument("input", nargs="?", type=Path)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                    help="Unified checkpoint directory containing model.safetensors.index.json")
    ap.add_argument("--ref-audio", type=Path, help="Thinker reference WAV")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--attention", choices=("sdpa", "flash_attention_2"), default="sdpa")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tail-seconds", type=float, default=5.0)
    ap.add_argument("--tail-audio", type=Path)
    ap.add_argument("--text")
    ap.add_argument("--text-at", type=int, default=6)
    ap.add_argument("--receipt")
    ap.add_argument("--receipt-delay-chunks", type=int, default=2)
    # --- talker 侧 ---
    ap.add_argument("--ref-wav", type=Path, help="Reference WAV for the Talker")
    ap.add_argument("--ref-token-file", type=Path, help="Matched voice tokens")
    ap.add_argument("--spk-audio", type=Path, default=None,
                    help="Talker reference WAV (default: HT_ref_audio.wav)")
    ap.add_argument("--max-ref-tokens", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None,
                    help="产物目录; 默认 results_wavs/<out-tag>")
    ap.add_argument("--out-tag", default=None)
    # 语音生成参数
    def _tpc_spec(v):
        if isinstance(v, int):
            return [v]
        vals = [int(x) for x in str(v).replace(" ", "").split(",") if x]
        if not vals:
            raise argparse.ArgumentTypeError("empty --tokens-per-chunk")
        return vals
    ap.add_argument("--tokens-per-chunk", type=_tpc_spec, default=None,
                    help="每个分块的语音 token 预算。默认每个 500 ms 分块分配 12 个。")
    ap.add_argument("--first-chunk-budget", type=int, default=None,
                    help="单独设置每轮回复首个分块的语音 token 数。"
                         "默认沿用 --tokens-per-chunk 的设置。")
    ap.add_argument("--max-tail-tokens", type=int, default=256,
                    help="Maximum speech tokens to finish each turn (default: 256)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--top-p", type=float, default=0.85)
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--min-p", type=float, default=0.01)
    ap.add_argument("--hidden-scale", type=float, default=1.0)
    ap.add_argument("--add-hidden", action=argparse.BooleanOptionalAction, default=True,
                    help="默认开: thinker hidden(4096) 经 adapter→projector_semantic 注入")
    ap.add_argument("--no-chunk-eos-stop", dest="chunk_eos_stop", action="store_false",
                    default=True, help="遇到 chunk_eos 时继续生成当前分块。")
    ap.add_argument("--chunk-eos-floor", type=int, default=0)
    ap.add_argument("--vocoder-chunk-size", type=int, default=25)
    ap.add_argument("--fp16-token2wav", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="检查过滤后的 token ID 解码结果是否与输出文本一致。")
    ap.add_argument("--skip-talker", action="store_true",
                    help="跳过 Talker，仅运行 Thinker 并记录推理轨迹。")
    return ap


def prepare_speaker(args, model):
    """Use the checkpoint's HT reference unless the caller selects another voice."""
    if args.skip_talker:
        return None
    voice = args.model / "assets/reference"
    if args.spk_audio is None:
        if args.ref_wav is not None or args.ref_token_file is not None:
            return None  # The checkpoint verifies the supplied WAV/token pair.
        args.ref_wav = voice / "HT_ref_audio.wav"
        args.ref_token_file = voice / "HT_ref_audio.json"
        if args.ref_token_file.is_file():
            return None  # Use the precomputed tokens.
        # Older checkpoints include the HT recording but not its tokens.
        args.spk_audio = args.ref_wav

    from importlib import import_module

    if not args.spk_audio.is_file():
        raise SystemExit(f"Reference audio not found: {args.spk_audio}")
    args.ref_wav = args.spk_audio
    package = type(model).__module__.rpartition(".")[0]
    runtime = import_module(package + ".streaming_venus_omni")
    tokens = runtime.extract_ref_speech_tokens(args.ref_wav, args.model / "assets/token2wav")
    if len(tokens) > 200:
        print(f"[ref] {len(tokens)} speech tokens. Consider --max-ref-tokens 200.", flush=True)
    print(f"[ref] {args.ref_wav.name}: {len(tokens)} speech tokens", flush=True)
    return tokens


def main(argv=None, *, on_delegate=None):
    args = build_argparser().parse_args(argv)
    args.model = args.model.resolve()
    if args.input is None:
        args.input = HERE / "cases" / {"audio":"road_trip.wav","omni":"speech_in.mp4","fdbv3":"order.wav","pa":"pa.wav"}[args.mode]
        if args.mode == "pa" and args.receipt is None:
            args.receipt = "手电筒已打开。"
    if args.tokens_per_chunk is None:
        args.tokens_per_chunk = [12]  # 默认每 500 ms 分块使用 12 个语音 token
    if args.first_chunk_budget == -1:
        args.first_chunk_budget = None
    tag = args.out_tag or f"venus_{args.mode}_e2e_{'hidden' if args.add_hidden else 'nohidden'}"
    outdir = args.out or (HERE / "results_wavs" / tag)

    import torch
    from transformers import AutoModel
    from importlib import import_module
    torch.manual_seed(args.seed)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, local_files_only=True,
                                     dtype=torch.bfloat16, skip_talker=args.skip_talker,
                                     attn_implementation=args.attention).eval().to(args.device)
    package = type(model).__module__.rpartition(".")[0]
    e2e = import_module(package + ".speech")
    spk_tokens = prepare_speaker(args, model)
    try:
        result, state, _ = replay_loop(args, args.mode, model, outdir, spk_tokens, on_delegate)
        if not args.skip_talker:
            (outdir / "speech_trace.json").write_text(json.dumps(model.session.talker.trace))
            tok = model.session.talker.tok
            ref_tokens = model.session.talker.ref_tokens
    finally:
        model.reset_session()

    if not args.skip_talker:
        # 保存本次会话的语音生成日志。
        log_rec = {"id": f"venus_{args.mode}_{args.input.stem}"}
        e2e.append_result_logs(
            log_rec, [d.get("input_text_ids") and tok.decode(d["input_text_ids"],
                                                         skip_special_tokens=True)
                  for d in state["chunk_details"]],
            hidden_path=f"online:{args.mode}:hidden={args.add_hidden}",
            is_streaming=True, emit_turn_eos=False,
            max_tail_tokens=args.max_tail_tokens,
            use_hidden=bool(args.add_hidden), spk_control=True,
            ref_speech_tokens=list(ref_tokens or []),
            gen=[], out_wav=str(outdir / "assistant.wav"),
            chunk_details=state["chunk_details"])
    print(f"[out] {outdir}", flush=True)
    return result


if __name__ == "__main__":
    main()

