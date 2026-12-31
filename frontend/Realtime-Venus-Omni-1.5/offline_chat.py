"""Read an entire video or audio clip and answer once."""
import argparse
import io
import json
import wave
from pathlib import Path

from infer import DEFAULT_MODEL, HERE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", help="Custom audio or video file")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--prompt", help="Question to append after the clip")
    parser.add_argument("--max-new-tokens", type=int,
                        help="Text token limit (default: 1536 for audio, 128 for video)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--text-only", "--skip-talker", "--skip_talker", action="store_true",
                        help="Skip loading the Talker and return text only")
    parser.add_argument("--out", type=Path, default=HERE / "output/offline")
    args = parser.parse_args()

    if args.input is None:
        args.input = HERE / "cases/football.mp4"
        if args.prompt is None:
            args.prompt = "这场比赛进球前后的比分分别是多少？请用一句话回答。"
    if not args.input.is_file():
        parser.error(f"Input file not found: {args.input}")

    import torch
    from transformers import AutoModel, AutoProcessor

    torch.manual_seed(args.seed)
    model = AutoModel.from_pretrained(
        args.model, trust_remote_code=True, dtype="auto",
        skip_talker=args.text_only, attn_implementation="sdpa",
    ).eval().cuda()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    video = args.input.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm", ".avi"}
    kind = "video" if video else "audio"
    if args.max_new_tokens is None:
        args.max_new_tokens = 128 if video else 1536
    content = [{"type": kind, kind: str(args.input)}]
    if args.prompt:
        content.append(args.prompt)
        print("Question:", args.prompt)
    response = model.chat(
        msgs=[{"role": "user", "content": content}], processor=processor,
        system_prompt=args.system_prompt, generate_audio=not args.text_only,
        max_new_tokens=args.max_new_tokens,
        speech_options={"seed": args.seed} if not video and not args.text_only else None,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    result = {k: v for k, v in vars(response).items() if k != "audio"}
    # The checkpoint synthesizes offline speech in segments and returns one waveform.
    segments = result.get("speech_segments")
    if segments:
        print(f"Speech segments: {len(segments)}")
        for i, segment in enumerate(segments, 1):
            if segment["end_sample"] == segment["start_sample"]:
                print(f"Warning: no audio for speech segment {i}.")
            elif not segment["finished"]:
                print(f"Warning: speech segment {i} reached the token limit.")
    if response.audio is not None and len(response.audio):
        wav = args.out / "assistant.wav"
        with io.BytesIO() as buffer:
            with wave.open(buffer, "wb") as out:
                out.setparams((1, 2, response.sample_rate, 0, "NONE", "not compressed"))
                out.writeframes(response.audio.astype("<i2", copy=False).tobytes())
            wav.write_bytes(buffer.getvalue())
        with wave.open(str(wav), "rb") as check:
            assert check.getnframes() == len(response.audio)
        result["wav"] = wav.name
    (args.out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    (args.out / "transcript.txt").write_text(response.text + "\n")
    print(response.text)
    print("output", args.out)


if __name__ == "__main__":
    main()
