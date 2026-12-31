# StreamingBench and OVO-Bench

Use one local checkout of each benchmark with its prepared data. In the configuration, set
`benchmarks.streamingbench.root` to e.g. `data/StreamingBench` and
`benchmarks.ovobench.root` to `data/OVO-Bench`. No additional options are required.
The adapter reads prompt constants as strings from the source files listed below without
importing the benchmark runners. Record the benchmark revisions used for each study.

Both protocols sample at one frame per second, cap the input at 128 frames and preserve aspect
ratio for the model's native 448-scale processor. Decoding uses three beams, at most 40,960
input tokens and 32 new tokens, with thinking and the TTS template disabled. Install FFmpeg
with libx264 and AAC support, Decord and the shared model dependencies. StreamingBench also
uses the audio utility from `minicpmo-utils`. Keep MoviePy available for audio fallback.

| Benchmark | `official` (default) | `recent16` |
| --- | --- | --- |
| StreamingBench | Last 60 seconds before a question. Proactive Output uses elapsed video since the start of monitoring. | Last 16 seconds of each eligible clip, including each poll. |
| OVO-Bench | Entire released prefix for each question or probe. | Last 16 seconds of each prefix, including every forward probe. |

The default run uses the official window. For a separate context-length study, select `--window recent16` or `--window both`. The window changes media only. A shorter clip is never extended. Use the same window for
`run` and `score`. Report different windows separately. For example, run these commands per benchmark
after setting the configuration paths.

```sh
for bench in streamingbench ovobench; do
  omni-eval check --config config.json --bench "$bench"
  omni-eval run --config config.json --bench "$bench" --window official
  omni-eval score --config config.json --bench "$bench" --window official
done
```

## StreamingBench

1. Extract the [StreamingBench code at revision 8929923](https://github.com/THUNLP-MT/StreamingBench/tree/89299232c4cc1cc3721951173c5f107b48cf6877) into `data/StreamingBench`. Keep the included question JSON files and prompt modules.
2. Download all ZIPs from the [video release](https://huggingface.co/datasets/mjuicem/StreamingBench/tree/main). Extract each archive into the corresponding directory below, relative to the StreamingBench checkout.

| ZIP filename | Destination |
| --- | --- |
| `Real-Time Visual Understanding_*.zip` | `data/real` |
| `Sequential Question Answering_*.zip` | `data/sqa` |
| `Proactive Output_*.zip` | `data/proactive` |
| All other ZIPs | `data/omni` |

3. Run `(cd data/StreamingBench/scripts && bash preprocess.sh)` from the evaluation project.
   The [upstream script](https://github.com/THUNLP-MT/StreamingBench/blob/89299232c4cc1cc3721951173c5f107b48cf6877/scripts/preprocess.sh)
   moves and renames MP4s and rewrites paths in its annotation files. Use a fresh extraction.
   Verify the resulting layout before inference.

```text
StreamingBench/
  src/
    benchmark/{StreamingBench,StreamingBenchSQA,StreamingBenchProactive}.py
    data/questions_{real,omni,sqa,proactive}.json
    data/videos/*.mp4
```

Use the full Proactive Output set of 250 questions. Annotation video names are resolved
relative to `src/data/videos`. Five timestamp repairs in `streamingbench.py` are applied in
memory only when the exact video name and original timestamp match. They repair one malformed
timestamp, two swapped fields and two timestamps beyond the last playable second.

- Each clip is cut with FFmpeg, including audio when present. The helper pads or trims audio
  to one second at 16 kHz per frame. The model receives interleaved frames and segments with
  the checkpoint's default audio merging enabled. Silent clips without audio tracks use vision alone.
- The multiple-choice prompt adds a strict single-letter instruction. The parser accepts the
  initial A–D or a final explicit choice. Invalid choices count as wrong. As in the released
  four-slot template, extra options are ignored. Sequential QA includes earlier annotated turns
  in the same conversation, including their answers.
- Proactive Output polls every second from one second after the start through four seconds
  after the reference time. An affirmative response containing `yes` triggers a second query
  on the same clip. Credit requires both a trigger within two seconds of the target and the
  required string in the second answer. No trigger earns zero.
- Overall accuracy is question-weighted across all 4,500 questions. The visual, omni-source
  and contextual groups contain 2,500, 1,000 and 1,000 questions respectively. The contextual
  group includes both context tasks from the omni split, Sequential QA and Proactive Output.

## OVO-Bench

1. Place the [OVO-Bench release](https://github.com/JoeLeelyf/OVO-Bench) in `data/OVO-Bench`.
   The evaluator uses [constant.py](https://github.com/JoeLeelyf/OVO-Bench/blob/main/constant.py)
   and [data/ovo_bench_new.json](https://github.com/JoeLeelyf/OVO-Bench/blob/main/data/ovo_bench_new.json).
2. Download all 15 [pre-cut video parts](https://huggingface.co/datasets/JoeLeelyf/OVO-Bench/tree/main)
   from `chunked_videos.tar.partaa` through `chunked_videos.tar.partao` into `data/OVO-Bench/data`.
   Budget about 144 GB for the downloads plus room for extraction. The source videos and the
   upstream chunking environment are optional when using these parts.
3. Concatenate the parts in order and extract. The forward probes use a zero-based index.

```sh
(cd data/OVO-Bench/data && export LC_ALL=C && cat chunked_videos.tar.parta[a-o] | tar -xf -)
```

```text
OVO-Bench/
  constant.py
  data/ovo_bench_new.json
  data/chunked_videos/{id}.mp4
  data/chunked_videos/{id}_{index}.mp4
```

Inference uses video only, without a system prompt. The four templates in `constant.py`
are read with trailing whitespace stripped from each line. The long-context frame cap
uniformly subsamples the integer-second grid. In `recent16`, boundaries come from the
first and last frame timestamps of the playable prefix.

There are 1,640 work units and 3,035 answers. The runner saves every probe for a row together.
It follows the released offline scoring rules, including case-sensitive letter containment,
concatenated digits for REC and the expected Yes/No substring or matching single initial for
SSR and CRR. The overall score is the mean of the following three group scores. Each group
averages subtask accuracies equally. Each subtask counts every probe once.

| Group | Subtasks |
| --- | --- |
| Backward tracing | EPM, ASI, HLD |
| Real-time visual perception | STU, OJR, ATR, ACR, OCR, FPD |
| Forward active responding | REC, SSR, CRR |

A limited smoke test reports the groups and subtasks present in that subset. Only a full run
is comparable to the benchmark totals.
