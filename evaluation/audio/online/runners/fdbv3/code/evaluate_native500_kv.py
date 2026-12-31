"""Run full-duplex inference with Realtime-Venus-Omni-1.5 on public FDB v3 recordings."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys

from prepare_data import GOLD_SHA256, load_gold, result_lock, validate_recording, write_json


PROFILE = Path(__file__).resolve().parents[1] / "protocol"
PROTOCOL = json.loads((PROFILE / "inference_reference.json").read_text(encoding="utf-8"))
DUPLEX_KEYS = (
    "force_listen_count", "decode_mode", "max_new_speak_tokens_per_chunk",
    "temperature", "top_k", "top_p", "length_penalty", "delegate_max_tokens", "delegate_max_units",
)
SAMPLE_RATE = 16_000
UNIT_SAMPLES = SAMPLE_RATE * PROTOCOL["chunk_ms"] // 1000
MAX_TAIL_UNITS = PROTOCOL["post_silence_seconds"] * 1000 // PROTOCOL["chunk_ms"]


def recordings(audio_root, scenarios, smoke, selected):
    paths = sorted(audio_root.glob("*/input.wav"))
    if selected is not None:
        paths = [path for path in paths if path.parent.name == selected]
    if smoke:
        paths = paths[:1]
    expected = 1 if smoke else PROTOCOL["samples"]
    if len(paths) != expected:
        raise ValueError(f"Expected {expected} input WAVs, found {len(paths)} under {audio_root}")
    rows = [(path, validate_recording(path.parent.name, scenarios)) for path in paths]
    if not smoke and len({scenario for _, scenario in rows}) != 79:
        raise ValueError("The 100 FDB v3 recordings must cover 79 scenarios")
    return rows


def load_processor(model, backend):
    from venus_model.merged import checkpoint_directory, is_merged_checkpoint
    from venus_model.talker import StreamingTalker, talker_reference

    model = checkpoint_directory(model)
    if not is_merged_checkpoint(model):
        raise ValueError("Use the merged Realtime-Venus-Omni-1.5 checkpoint")
    import transformers

    if transformers.__version__ != "4.57.1":
        raise RuntimeError("Install the repository requirements for Transformers 4.57.1")
    sys.path.insert(0, str(backend))
    from core.processors.unified import UnifiedProcessor
    from core.schemas.duplex import DuplexConfig

    speaker = talker_reference(model)
    reference = model / "assets/reference/HT_ref_audio.wav"
    processor = UnifiedProcessor(
        model_path=str(model),
        device="cuda",
        ref_audio_path=str(reference),
        # The streaming Talker synthesizes speech separately from the Duplex decoder.
        duplex_config=DuplexConfig(generate_audio=False, **{key: PROTOCOL[key] for key in DUPLEX_KEYS}),
        preload_both_tts=False,
        compile=False,
        attn_implementation=PROTOCOL["attn_implementation"],
        minicpmo_audio_chunk_seconds=PROTOCOL["chunk_ms"] / 1000,
        load_merged_talker=True,
    )
    from venus_model.thinker import thinker_class

    if not isinstance(processor.model.llm, thinker_class()):
        raise TypeError("The Duplex checkpoint did not initialize the shared Thinker")

    merged = processor.merged_model
    assets = model / "assets"
    talker = StreamingTalker(
        processor.model.duplex,
        model=merged.talker,
        load_vocoder=merged.load_vocoder,
        assets=assets / "token2wav",
        tokenizer=assets / "talker_tokenizer/tokenizer.json",
        reference=speaker,
    )
    return processor, talker


def replay(processor, talker, audio_path, prompt):
    import librosa
    import numpy as np
    import soundfile as sf

    audio, rate = sf.read(audio_path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE)
    if not len(audio):
        raise ValueError(f"Empty recording: {audio_path.parent.name}")
    audio = np.pad(audio, (0, -len(audio) % UNIT_SAMPLES))
    units = audio.reshape(-1, UNIT_SAMPLES)
    silence = np.zeros(UNIT_SAMPLES, dtype=np.float32)

    talker.begin_session()
    duplex = processor.set_duplex_mode()
    decoder = processor.model.duplex
    interrupt_id = decoder.tokenizer.convert_tokens_to_ids("<|interrupt|>")
    trace = []
    calls = []
    assistant_spoke = False
    duplex.prepare(system_prompt_text=prompt)
    try:
        for index in range(len(units) + MAX_TAIL_UNITS):
            tail = index >= len(units)
            cache = processor.model.audio_past_key_values
            kv_before = 0 if cache is None else int(cache.self_attention_cache.get_seq_length())
            duplex.prefill(audio_waveform=silence if tail else units[index])
            cache = processor.model.audio_past_key_values
            kv_after = 0 if cache is None else int(cache.self_attention_cache.get_seq_length())
            cursor = len(decoder.total_ids)
            result = duplex.generate()
            waveform = None
            if result.is_delegate:
                talker.cursor = len(decoder.total_hidden)
            else:
                interrupted = interrupt_id in decoder.total_ids[cursor:]
                waveform, _, _ = talker.step(
                    listen=result.is_listen,
                    turn_ended=result.end_of_turn and not interrupted,
                    interrupted=interrupted,
                )
            duplex.finalize()
            if result.is_delegate:
                calls.append(result.delegate_text)
            trace.append({
                "chunk": index,
                "tail": tail,
                "state": "delegate" if result.is_delegate else "listen" if result.is_listen else "speak",
                "text": result.delegate_text if result.is_delegate else result.text,
                "whisper_kv_in": kv_before,
                "whisper_kv_out": kv_after,
                "audio_samples": int(waveform.size) if waveform is not None and not result.is_listen else 0,
            })
            if result.is_delegate:
                continue
            # Talker can buffer speech across consecutive speak units.
            if not result.is_listen:
                assistant_spoke = True
            elif tail and assistant_spoke:
                break
    finally:
        duplex.stop()
        duplex.cleanup()
    if not any(unit["whisper_kv_in"] > 0 for unit in trace[1:]):
        raise RuntimeError(f"No Whisper history was reused for {audio_path.parent.name}")
    return calls, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--audio-root", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--backend", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--recording", help="Official recording directory name for a single-recording smoke")
    args = parser.parse_args()
    if args.recording and not args.smoke:
        parser.error("--recording requires --smoke")

    logging.basicConfig(level=logging.INFO)
    scenarios = load_gold(args.upstream)
    cases = recordings(args.audio_root, scenarios, args.smoke, args.recording)
    if PROTOCOL["scoring_gold_sha256"] != GOLD_SHA256:
        raise ValueError("The inference protocol and scorer specify different FDB v3 gold files")
    raw_prompt = (PROFILE / PROTOCOL["tool_definition_source"]).read_bytes()
    if hashlib.sha256(raw_prompt).hexdigest() != PROTOCOL["system_prompt_sha256"]:
        raise ValueError("The saved 12-tool prompt differs from the reference")

    import torch

    path = args.output_dir / ("smoke" if args.smoke else "full")
    path.mkdir(parents=True, exist_ok=True)
    from venus_model.talker import _vocoder_audio_io

    with result_lock(path), torch.inference_mode(), _vocoder_audio_io():
        processor, talker = load_processor(args.model, args.backend)
        output = path / "predictions.jsonl"
        temporary = output.with_suffix(".partial")
        with temporary.open("w", encoding="utf-8") as stream:
            for index, (audio, scenario) in enumerate(cases, 1):
                recording = audio.parent.name
                seed = int(hashlib.sha256(recording.encode("utf-8")).hexdigest()[:8], 16)
                torch.manual_seed(seed)
                calls, trace = replay(processor, talker, audio, raw_prompt.decode("utf-8"))
                row = {"recording": recording, "scenario_id": scenario, "delegate_instructions": calls}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                write_json(path / "traces" / f"{recording}.json", trace)
                print(f"{index}/{len(cases)} {recording}: {len(calls)} delegate events", flush=True)
        (path / "scores.json").unlink(missing_ok=True)
        temporary.replace(output)
        write_json(path / "inference_protocol.json", dict(
            PROTOCOL, samples=len(cases),
            thinker_attention=processor.model.config._attn_implementation,
        ))


if __name__ == "__main__":
    main()
