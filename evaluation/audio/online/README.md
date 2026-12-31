# Online audio evaluation

| Benchmark | `--bench` | Protocol |
| --- | --- | --- |
| [FDB v3](benchmarks/fdbv3.py) | `fdbv3` | 500 ms input units, native Whisper KV, Talker, sampling, and the 12-tool prompt |
| [FDB v1.5](benchmarks/fdb_v1_5.py) | `audio/fdb_v1.5` | Duplex audio replay using the bundled Full-Duplex-Bench evaluator |

Activate the [shared environment](../../README.md#quick-start) and run these examples
from `evaluation/` (`cd evaluation` from the repository root). The shared checkpoint
is at `../weights/model/` unless you set `REALTIME_VENUS_MODEL_PATH`.
The unified launcher accepts `fdb-v3` and `fdb-v1.5` as well as the native IDs above.
Configuration paths resolve relative to each configuration file.

## FDB v3

Use the merged model from the [Quick start](../../README.md#quick-start).
Thinker and Talker load from that same checkpoint. Talker uses the
reference voice and vocoder under the checkpoint's `assets/` directory.

```sh
python audio/online/runners/fdbv3/code/prepare_data.py --data-dir data
test -f fdbv3.local.json || cp online.fdbv3.config.example.json fdbv3.local.json
python online_eval.py check --config fdbv3.local.json --bench fdbv3
```

The preparation command downloads the 100 public input recordings and verifies the original
gold and scorer sources. If you already downloaded the official ZIP, pass
`--audio-zip /path/to/fdb_v3_data_released.zip`. The preparation command writes
data under `evaluation/data/`. Edit the [configuration](../../online.fdbv3.config.example.json)
in your local copy if the checkpoint or data lives elsewhere. [Official FDB v3 release](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/main/v3)

Run inference and scoring for one recording. Set `OPENAI_API_KEY` in your shell
before scoring with `gpt-4o`.

```sh
CUDA_VISIBLE_DEVICES=0 python online_eval.py smoke --config fdbv3.local.json --bench fdbv3
python online_eval.py score --config fdbv3.local.json --bench fdbv3 -- --smoke
```

Sampling can produce a case with no matching tool call. In that case, the smoke score
command prints the metrics and exits without publishing a score report.
To pick a different recording, append `-- --recording RECORDING_DIRECTORY` to the
inference smoke command. Select a directory name under `data/fdb_v3_data_released/`.

Pass the same configuration to the unified launcher. Use `--stage infer` to run without GPT-4o, or run inference and scoring together as follows.

```sh
bash run_eval.sh --suite audio-online --bench fdb-v3 --config fdbv3.local.json --gpus 0
```

FDB v3 uses the 12-tool prompt, original input recordings, and 500 ms chunks with
native Whisper KV. Decoding samples with `temperature=0.7`, `top_k=20`, `top_p=0.8`
and up to 20 spoken tokens per chunk. The first three chunks force listening.
The runner captures delegate calls without sending tool responses back to the
model. The GPT-4o request contains the tool name and the
expected and predicted arguments. The FDB v3 scorer computes tool-selection F1,
argument accuracy and `Pass@1`. FDB v3 scores may fluctuate across runs because the evaluation set contains only 100 recordings.

The runner reads the [inference settings](runners/fdbv3/protocol/inference_reference.json)
and seeds sampling separately for each recording. After the input ends, it sends up to
30 seconds of silence and stops at the first listen unit after speech. The run saves
the selected attention implementation and sample count in `inference_protocol.json`.

With the example configuration, inference writes `predictions.jsonl` and per-recording
traces under `work/online-fdbv3/fdbv3/results/smoke/` or `full/`. Publishing new
predictions removes the previous `scores.json` for that split. Score again to
generate a report with the current predictions' SHA-256 digest.
[12-tool prompt](runners/fdbv3/protocol/system_prompt.txt) · [Reported scores](../../docs/reported_results.json)

## FDB v1.5

Get the benchmark audio from the upstream dataset distribution and preserve its task folders. The bundled runner includes the client, server, protocol and reference WAV. Set `audio_fdb_reference_audio` to use a different reference WAV. [FDB v1 and v1.5 release](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/main/v1_v1.5) · [Bundled runner](runners/fdb_v1.5/) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

Set these fields in `config.json`. The dataset root should contain the four task folders
defined in the local protocol. Each numeric case directory needs `input.wav` and
`clean_input.wav`. Scoring also reads `input.json`, `clean_input.json` and the
`timestamps` pair in `metadata.json`.

```json
{
  "model": "../weights/model",
  "work_directory": "work/online",
  "bindings": {
    "audio_fdb_data_root": "assets/fdb-v1.5"
  }
}
```

Command-line overrides after `--` take precedence over benchmark settings, then
[protocol defaults](runners/fdb_v1.5/protocol/config.json). The local server requires
500 ms frames. The [prompt](runners/fdb_v1.5/system_prompt.txt) is read by the client.
Each case is replayed twice against the same service, once per input. To check one
pair from `user_interruption` and run inference with the shared environment, use

```sh
python online_eval.py smoke --config config.json --bench audio/fdb_v1.5 -- --check --with-server
python audio/online/fdb_v1_5.py --config config.json --stage smoke --gpus 0
```

For an existing service, use the [native runner](runners/fdb_v1.5/README.md) with
`-- --server-url URL`. Use `--stage infer` for full inference.

### Local single-model scoring

This optional protocol uses the upstream behaviour prompt, formatter and parser
with your judge. It reports behaviour rates and local speech timings for one
model. For official benchmark scores, follow the upstream evaluation instructions.

Use a separate environment for speech recognition. Install a compatible PyTorch
build there and install the remaining packages with that environment's Python.
Keep the shared environment for inference.

```sh
python -m venv .venv-fdb-asr
.venv-fdb-asr/bin/python -m pip install torch torchaudio
.venv-fdb-asr/bin/python -m pip install qwen-asr==0.0.6 transformers==4.57.6 soundfile scipy onnxruntime 'openai>=1.58,<3'
```

Create `fdb-v1.5.score.local.json` in `evaluation/`. Set paths relative to
that file or use absolute paths. To relocate it, set `score_config` in
`benchmarks["audio/fdb_v1.5"]` using a path relative to `config.json`.
Supply the [upstream evaluation directory](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/main/v1_v1.5/evaluation)
containing `eval_behavior.py` and `instruction/behavior.txt`, a
[MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo) checkout with
`vad/vad.py` and `assets/vad_model/silero_vad.onnx`, and local Qwen model weights.

```json
{
  "asr_python": ".venv-fdb-asr/bin/python",
  "asr_model": "weights/Qwen3-ASR-1.7B",
  "aligner": "weights/Qwen3-ForcedAligner-0.6B",
  "vad_root": "assets/MiniCPM-o-Demo",
  "evaluation_dir": "assets/Full-Duplex-Bench/v1_v1.5/evaluation",
  "judge_config": "judge.local.json"
}
```

ASR defaults to the first visible accelerator (`cuda:0`). For CPU transcription,
add `"device": "cpu"` to the scoring configuration. This uses float32 for both
ASR and alignment. The accelerator path uses bfloat16.

In `judge.local.json`, provide an OpenAI-compatible chat endpoint and its model
name. Set the named API key in your environment. Only the behaviour prompt and
paired transcripts are sent to the judge. Scoring requests a fresh verdict for
each case. The runner retries incomplete or malformed replies up to five times
with the same endpoint and request settings.

```json
{
  "base_url": "https://your-judge.example/v1",
  "model": "your-judge-model",
  "api_key_env": "OPENAI_API_KEY",
  "request_options": {"temperature": 0}
}
```

```sh
.venv-fdb-asr/bin/python audio/online/fdb_v1_5.py --config config.json --stage score-smoke --gpus 0
```

For the complete dataset, use `--stage score` after full inference, or
`--stage all` in the shared environment for both steps if both PyTorch builds
use the same accelerator runtime. If their runtime versions differ, launch
scoring in the ASR environment from a fresh shell, as above. Results live under
`work/online/audio-fdb_v1.5/results/{smoke,full}/`. Each case keeps both
waveforms, `speech.json` and `verdict.json`. The split's `scores.json` contains
per-task counts and rates. The target is `C_RESPOND` for `user_interruption` and
`C_RESUME` for the other tasks. Stop latency starts at the annotated overlap
onset. Response latency starts at its end. Both use the original input's
model output. The report lists the number of observed events, plus the mean and
median latency in seconds. Missing events are excluded from latency averages.
