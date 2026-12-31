"""Single-GPU audio inference with resumable JSONL predictions."""
import os
import argparse
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer
from venus_model import checkpoint_directory, load_checkpoint
from venus_model.whisper import patch_transformers_cache_seen_tokens, patch_minicpm_whisper_encoder
from .media import input_fingerprint, load_rows, make_message
from .storage import atomic_jsonl_dump


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        required=True,
    )
    parser.add_argument(
        "--data_file",
        required=True,
    )

    parser.add_argument("--audio_dir", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument(
        "--system_prompt",
        default="You are a helpful assistant.",
        help="Optional system prompt prepended to every conversation.",
    )
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be > 0")

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Only single-process inference is supported")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for offline audio inference")
    device = torch.device("cuda:0")
    output_path = Path(args.output)
    if output_path.resolve() == Path(args.data_file).resolve():
        raise ValueError("Output must differ from input")
    audio_dir = str(Path(args.audio_dir).resolve()) if args.audio_dir else ""
    rows = load_rows(Path(args.data_file), audio_dir, args.limit)
    if not rows:
        raise ValueError("Empty input")
    metadata_path = output_path.with_suffix(".metadata.json")
    settings = {k: getattr(args, k) for k in (
        "model_path", "data_file", "batch_size",
        "max_new_tokens", "num_beams", "system_prompt"
    )}
    dataset_sha256 = input_fingerprint(rows)
    settings.update(audio_dir=audio_dir, total_input_rows=len(rows), dataset_sha256=dataset_sha256)
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        changed = [k for k, val in settings.items() if previous.get(k) != val]
        if changed:
            raise ValueError(f"Run settings changed: {changed}. Choose a new --output_dir.")
    elif output_path.exists() and output_path.stat().st_size:
        raise ValueError("Cannot resume predictions without metadata")
    else:
        atomic_jsonl_dump(dict(settings, do_sample=False, enable_thinking=False,
                               sample_rate=16000, mono=True, started_at_unix=time.time()),
                          metadata_path)

    results = {}
    if output_path.exists():
        with output_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                index = record["index"]
                if index in results or not 0 <= index < len(rows):
                    raise ValueError("Duplicate or invalid prediction index")
                if record.get("dataset_sha256") != dataset_sha256:
                    raise ValueError("Prediction dataset fingerprint differs. Choose a new --output_dir.")
                if not record.get("error"):
                    results[index] = record
    pending = [row for row in rows if row["index"] not in results]
    if not pending:
        print(f"All {len(rows)} predictions already saved")
        return

    checkpoint = checkpoint_directory(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint),
        trust_remote_code=True,
        local_files_only=True,
        fix_mistral_regex=True,
    )
    patch_transformers_cache_seen_tokens()

    model = load_checkpoint(
        checkpoint,
        init_vision=False,
        device_map=None,
    ).eval().to(device)
    patch_minicpm_whisper_encoder(model)

    for start in tqdm(range(0, len(pending), args.batch_size)):
        batch = pending[start : start + args.batch_size]
        messages = [make_message(row, args.system_prompt) for row in batch]
        with torch.inference_mode():
            answers = model.chat(
                msgs=messages,
                tokenizer=tokenizer,
                do_sample=False,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                enable_thinking=False,
                use_tts_template=True,
                generate_audio=False,
            )
        if not isinstance(answers, list):
            answers = [answers]
        for row, answer in zip(batch, answers, strict=True):
            record = row.copy()
            paths = row["audio_path"]
            filenames = Path(paths).name if isinstance(paths, str) else [Path(path).name for path in paths]
            record.update(
                {
                    "index": row["index"],
                    "audio_filename": filenames,
                    "prediction": "" if answer is None else str(answer).strip(),
                    "error": None,
                    "dataset_sha256": dataset_sha256,
                }
            )
            results[row["index"]] = record
        atomic_jsonl_dump([results[i] for i in sorted(results)], output_path)
    print(f"Saved {len(results)} predictions")


if __name__ == "__main__":
    main()
