# Offline audio-visual multiple choice

Run the commands below from `omni/offline/` with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) and the `parquet` extra installed. The directories match [config.example.json](../config.example.json). Each benchmark has its own `root`. Set `options.annotation` relative to that root to override its annotation filename.

## Daily-Omni

Download the full [Daily-Omni release](https://huggingface.co/datasets/liarliar/Daily-Omni/tree/main). The archive contains the capitalized `Videos/` directory and paired WAV files.

```sh
hf download liarliar/Daily-Omni qa.json Videos.tar --repo-type dataset --local-dir data/Daily-Omni
tar -xf data/Daily-Omni/Videos.tar -C data/Daily-Omni
omni-eval check --config config.json --bench daily_omni
```

## WorldSense

Use the [WorldSense test split packaged by LMMs-Lab](https://huggingface.co/datasets/lmms-lab/WorldSense/tree/main). It provides the separate WAV tracks and Parquet annotations. Extract all eight audio and four video archives at the dataset root. Subtitles are unused.

```sh
hf download lmms-lab/WorldSense --repo-type dataset --local-dir data/WorldSense \
  --include 'data/test-*.parquet' 'audios_chunk_*.zip' 'videos_chunk_*.zip'
for archive in data/WorldSense/*_chunk_*.zip; do
  unzip -qn "$archive" -d data/WorldSense
done
omni-eval check --config config.json --bench worldsense
```

## OmniVideoBench

Request access to [OmniVideoBench](https://huggingface.co/datasets/NJU-LINK/OmniVideoBench) and run `hf auth login` with the approved account. Convert all rows in the release's `data.parquet` to the flat JSON layout.

```sh
hf download NJU-LINK/OmniVideoBench --repo-type dataset --local-dir data/OmniVideoBench \
  --include 'data.parquet' 'videos/*.mp4'
python - <<'PY'
import json
from pathlib import Path
import pyarrow.parquet as pq

root = Path("data/OmniVideoBench")
rows = pq.read_table(root / "data.parquet").to_pylist()
(root / "data.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
PY
omni-eval check --config config.json --bench omnivideobench
```

## LVOmniBench

Request access to [LVOmniBench](https://huggingface.co/datasets/KD-TAO/LVOmniBench) and sign in with `hf auth login`. Use the complete JSON and the matching MP4 files directly.

```sh
hf download KD-TAO/LVOmniBench --repo-type dataset --local-dir data/LVOmniBench \
  --include 'data.json' 'videos/*.mp4'
omni-eval check --config config.json --bench lvomnibench
```

## Expected files

| Benchmark key | Expected questions | Annotations | Media relative to the dataset root |
| --- | ---: | --- | --- |
| `daily_omni` | 1,197 | `qa.json` | `Videos/{video_id}/{video_id}_video.mp4` and `Videos/{video_id}/{video_id}_audio.wav` |
| `worldsense` | 3,172 | `WorldSense.tsv` or `data/test-*.parquet` | `videos/{video}.mp4` and `audios/{video}.wav` |
| `omnivideobench` | 1,000 | `data.json` | `videos/{video}.mp4` |
| `lvomnibench` | 1,014 | `data.json` | `videos/{video_id}.mp4` |

WorldSense prefers the TSV if both formats exist. Install the `parquet` extra to use the original Parquet split. Three-choice questions retain their three labels. OmniVideoBench accepts a flat list with one question per row or a list of videos with nested `questions`. LVOmniBench uses the original question IDs including leading zeros.

## Inference

These are the evaluated input and decoding settings. Each benchmark uses its own prompt and its own choice parser. The prompt strings in the modules preserve punctuation and newlines for reproducibility.

| Benchmark | Frame cap | Input tokens | New tokens | Beams | Audio handling |
| --- | ---: | ---: | ---: | ---: | --- |
| Daily-Omni | 128 | 32,768 | 128 | 3 | Sidecar WAV |
| WorldSense | 64 | 32,768 | 128 | 1 | Sidecar WAV |
| OmniVideoBench | 128 | 40,960 | 32 | 3 | Partition the complete track between frame timestamps. Use full audio attention within each encoder window. |
| LVOmniBench | 128 | 40,960 | 32 | 3 | Partition the track for videos up to 256 seconds. For longer videos take one second on either side of each timestamp, clipped to the video. Use one-second audio chunks. |

Daily-Omni and WorldSense follow the OmniEvalKit multiple-choice setup. Decord selects one frame per whole second. Videos longer than the frame cap use the midpoint of each equal-width bin on a 100 ms grid. Librosa resamples the separate mono waveform to 16 kHz and splits it at those timestamps. The model receives interleaved frames and audio, the checkpoint’s system prompt, the TTS template and merged audio embeddings. No subtitles or captions are supplied.

OmniVideoBench and LVOmniBench use embedded audio and native image aspect ratios, with a one-frame-per-second candidate grid uniformly capped at 128 frames. The model uses its default English omni system message, separate audio embeddings and no TTS template. The LVOmniBench test release has audio on every clip. The data and prompt conventions follow the OmniVideoBench loader and the LVOmniBench OmniEval framework.

## Reading the scores

All overall scores are percentages of questions answered correctly. The breakdowns also use question counts. Each question belongs to multiple breakdowns, so sum counts only within a single axis.

- Daily-Omni reports question type, video category and duration in seconds.
- WorldSense reports video domain, task, task domain and duration. A specific one-token audio embedding alignment failure is counted as incorrect and reported under `alignment_failures`. Other runtime failures propagate for retry.
- OmniVideoBench reports audio type, question type and duration in minutes. Each bin includes its upper end. Videos longer than 30 minutes contribute to the overall score and the `>30` bin.
- LVOmniBench reports difficulty, task, broader task group, audio type and video category. Its benchmark-specific fallback can extract a letter even from prose.

An unparsed response counts as incorrect. Daily-Omni and WorldSense use deterministic letter and option-text matching without a model judge. More verbose answers may differ from other versions of OmniEvalKit. The loaders and metrics are independent implementations. No benchmark data or evaluation toolkit is bundled.
