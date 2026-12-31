# Online Duplex evaluation

Use `bash run_eval.sh --suite omni-online --bench NAME` from `evaluation/` after [configuration](#configure). The launcher accepts the native IDs below. Short names include `omnimmi` for `openmmi` (OmniMMI-PA), `omnilife-text` and `omnilife-speech`.

| `--bench` | Metric | Input and decoding |
| --- | --- | --- |
| `interactionbench` | Overall | 2 FPS, visual, greedy, 128 tokens per unit |
| `omniinteract` | IA-QTF1 | 2 FPS, native Whisper KV, greedy, 128 tokens per unit, aligned transcript |
| `omni-life/text` | Scene accuracy | 2 FPS, native Whisper KV, greedy, 20 tokens per unit |
| `omni-life/speech` | Scene accuracy | 2 FPS, native Whisper KV, greedy, 20 tokens per unit |
| `vispeak` | Task-macro score | 2 FPS, visual, greedy, 128 tokens per unit |
| `openmmi` | PA micro F1 | 2 FPS, visual, greedy, 128 tokens per unit |
| [Memory](memory/README.md) | | InteractionBench and OmniVideoBench |

Omni online evaluation uses 500 ms decision units. See the [reported results](../../docs/reported_results.json) for the technical report’s metrics and measurement details.

The Python modules under [benchmarks/](benchmarks/) define each profile and its supported actions. [runners/](runners/) contains the supporting code for the standard profiles.

## Configure

Use the [shared evaluation environment](../../README.md#quick-start). The upstream releases provide the datasets and benchmark specifications. The runners also use the local inputs listed below. Preserve the benchmark data layout under `benchmark_root`, which defaults to `assets/benchmark_tree/`.

| Profile | Additional inputs | Upstream benchmark |
| --- | --- | --- |
| `interactionbench` | [Generate both 2 FPS catalogs](#prepare-interactionbench) from the release | [InteractionBench](https://github.com/Espere-1119-Song/InteractionBench) |
| `omni-life/text`, `omni-life/speech` | [Build the r3.4 catalog](#prepare-omni-life) from media, tasks and rubrics | [Omni-Life](https://mengzehong.com/omni-life/) |
| `omniinteract` | [Build the 250-video manifest](#omniinteract-talker) and provide a local forced aligner for scoring | [OmniInteract](https://github.com/Lucky-Lance/OmniInteract) |
| `vispeak` | [OneStreamer evaluation files](#prepare-vispeak), media and a Moonshot API key | [ViSpeak](https://github.com/HumanMLLM/ViSpeak) |
| `openmmi` | [Proactive subset annotations and videos](#omnimmi-pa) | [OmniMMI](https://github.com/OmniMMI/OmniMMI) |
| `memory/interactionbench`, `memory/omnivideobench` | [Generate the cohort or catalog](memory/README.md) from annotations and media | [InteractionBench](https://github.com/Espere-1119-Song/InteractionBench) · [OmniVideoBench](https://huggingface.co/datasets/NJU-LINK/OmniVideoBench) |

The [PA Delegate smoke test](#pa-delegate-smoke-test) uses two local recordings and a compatible deployed service.

```sh
test -f config.json || cp online.config.example.json config.json
bash run_eval.sh --suite omni-online --bench interactionbench --stage check
```

Run the commands below from `evaluation/`. Use the merged checkpoint selected by
`REALTIME_VENUS_MODEL_PATH`. The shared runner includes the streaming adapters.
The default `config.json` is local. Set paths relative to the file containing
them and use paths without spaces for shell-based runners. Put common values
in `bindings` and overrides in `benchmarks.<name>.bindings`. See the
[binding registry](bindings.json) for the caller of each field.

For scoring InteractionBench (including Memory), Omni-Life, OmniInteract or
ViSpeak, set [`MOONSHOT_API_KEY`](https://platform.kimi.com/docs/get-api-key)
in your shell. Inference does not need this key. See the
[shared judge settings](../venus_kimi.py) for the model and temperature.

### Prepare InteractionBench

Use the upstream release for both the standard and [Memory](memory/README.md) profiles.
Install Git and FFprobe, then run the following commands once.

```sh
B="$PWD/assets/benchmark_tree"
mkdir -p "$B/codes"
git clone https://github.com/Espere-1119-Song/InteractionBench.git "$B/codes/interactionbench"
git -C "$B/codes/interactionbench" checkout f1bf0a44410e5c76f277019549b5365403c492da
python "$B/codes/interactionbench/scripts/prepare_data.py" --data "$B/sources/interactionbench" download
python omni/online/prepare_interactionbench.py --benchmark-root "$B" --config interactionbench.local.json
```

The script probes frame timestamps and writes two catalogs, one per context window.
It records hashes of the public inputs and scoring code. Both profiles use the same Moonshot key.

### Prepare Omni-Life

Place the r3.4 release in `assets/benchmark_tree/sources/OmniLife/`. Keep
`scenes.csv`, `media.zip`, the extracted videos, `task_audio/index.json`,
the WAVs referenced by the index, and the two files under `protocol/`
(`streaming-scoring.json` and `semantic-judge.json`). Both modes use this layout.

```sh
python omni/online/prepare_omnilife.py --config omnilife.local.json
```

The command checks 400 scenes and 331 distinct task recordings, then saves
a catalog, its manifest and a local configuration with the input checksums.
Both profiles stop at the end of the source media.

### Prepare ViSpeak

Put the video task directories directly under `assets/benchmark_tree/sources/vispeak/`.
Use the following [OneStreamer evaluation code](https://github.com/MCG-NJU/OneStreamer/tree/9e31b7229999af7c053e8b5c7171203c7421ee6e/Eval)
for the six annotation files, prompt builders and scoring functions.

```sh
B="$PWD/assets/benchmark_tree"
mkdir -p "$B/codes" "$B/sources/vispeak"
git clone --filter=blob:none --no-checkout https://github.com/MCG-NJU/OneStreamer.git "$B/codes/onestreamer"
git -C "$B/codes/onestreamer" checkout 9e31b7229999af7c053e8b5c7171203c7421ee6e -- \
  Eval/Proactive_Eval/ViSpeak-Bench Eval/run_script Eval/VLMEvalKit/vlmeval
```

The runner uses the bundled annotations from this checkout and checks any
additional annotation copy under the media root. Scoring verifies the two
upstream scoring files against the checksums in the [profile](benchmarks/vispeak.py).

## Run and score

Use `--stage infer` to run without judge credentials and `--stage score` to
score later. Use a fresh output directory per checkpoint and pass the same
directory to both stages. To use the generated configurations without passing
`--config` for each command, follow the [configuration lookup](../../docs/benchmarks.md#configuration)
or pass them explicitly as below.

```sh
bash run_eval.sh --suite omni-online --bench interactionbench --config interactionbench.local.json
bash run_eval.sh --suite omni-online --bench omnilife-text omnilife-speech --config omnilife.local.json
```

### Single-device smoke test

After preparing the inputs and setting `MOONSHOT_API_KEY`, run one profile or the loop below from `evaluation/`. Use a fresh output directory for each profile and checkpoint. Each pair of commands reads the same configuration.

```sh
set -e
for bench in interactionbench omniinteract omnilife_text omnilife_speech vispeak omnimmi; do
  out="runs/check-$bench"
  case "$bench" in
    interactionbench) cfg=interactionbench.local.json ;;
    omnilife_*) cfg=omnilife.local.json ;;
    *) cfg=config.json ;;
  esac
  python "omni/online/$bench.py" --config "$cfg" --stage smoke --gpus 0 --output-dir "$out"
  python "omni/online/$bench.py" --config "$cfg" --stage score-smoke --output-dir "$out"
done
```

The first command needs only inference inputs. The second can send predictions to a judge. Smoke scores cover only the selected items. Start a separate full run before requesting `--stage score`. See [Memory smoke tests](memory/README.md#score-a-smoke-run) for the two Memory entries.

| Profile | Smoke sample | Scoring inputs |
| --- | --- | --- |
| InteractionBench | Two items by default. Set `--limit 1`, `2` or `3` during smoke inference. | Generated checksums and `MOONSHOT_API_KEY` |
| OmniInteract | One video, four nested question slots | Annotations, forced aligner and `MOONSHOT_API_KEY` |
| Omni-Life text and speech | Two scenes per mode | r3.4 protocol files and `MOONSHOT_API_KEY` |
| ViSpeak | One gesture understanding item | Scorer and wrapper hashes and `MOONSHOT_API_KEY`. Only a timing hit needs semantic grading. |
| OmniMMI-PA | One alerting video | Local proactive event labels |

Omni-Life sends only replies that need semantic review to Kimi K3. Some scenes can be scored entirely by the timing and silence rules.

Set `INTERACTION_DEVICES`, `OMNIINTERACT_DEVICES` or `OMNILIFE_AUDIO_DEVICES`
to a comma-separated list, or set `CUDA_VISIBLE_DEVICES`. OpenMMI uses the
devices selected by `CUDA_VISIBLE_DEVICES`. A smoke run can use one device
if the model and Talker fit. ViSpeak uses available devices and accepts an optional comma-separated `VISPEAK_DEVICES` list. Runners that query available devices use `nvidia-smi` by default. Set `VENUS_FFMPEG` and `VENUS_FFPROBE` if the media tools are outside `PATH`.

### OmniInteract Talker

Place the [OmniInteract data](https://huggingface.co/datasets/lucky-lance/OmniInteract)
under `assets/benchmark_tree/sources/OmniInteract/data/`. The public release
must be complete even for the single-video smoke test.

```sh
python omni/online/runners/omniinteract/code/prepare_manifest.py \
  --dataset assets/benchmark_tree/sources/OmniInteract/data \
  --output assets/omniinteract.json
```

Set `bindings.omniinteract_manifest` to `assets/omniinteract.json` in `config.json`.

OmniInteract scores the words played to the user. The Talker generates audio from
the model transcript. The evaluator aligns the words to the waveform, maps them
to playback time and excludes speech cut off by interruptions. It uses that
aligned transcript for IA-QTF1.

For scoring, set `bindings.path_013` in `config.json` to the parent directory of
`Qwen3-ForcedAligner-0.6B/` and set `MOONSHOT_API_KEY` in your shell.
Alignment runs on CPU.

Keep `1q1a/video_json_map.json` and `1q1a_math/video_json_map.json` alongside the corresponding videos. For `1qna`, keep matching relative paths under `videos_bench/` and `annotations/`. The scorer derives the scene and scoring slots from these files and verifies the inference manifest. A complete run requires 250 videos and 1,430 slots.

Replay and score one video to check speech generation, playback and alignment.

```sh
python omni/online/omniinteract.py --stage smoke --gpus 0 --output-dir runs/check-alignment
python omni/online/omniinteract.py --stage score-smoke --output-dir runs/check-alignment
```

## PA Delegate smoke test

Replay two separate Chinese requests through a deployed 500 ms Duplex service.

| Fixture | Expected tool | Expected arguments | Mock backend receipt |
| --- | --- | --- | --- |
| 打开手电筒 | `set_flashlight` | `{"enabled": true}` | 手电筒已打开。 |
| 打开淘宝闪购 | `ask_backend` | `{"task": "打开淘宝闪购"}` | 淘宝闪购已打开。 |

Set `VENUS_PA_ENDPOINT` to your deployed inference URL. Set `VENUS_PA_APP_NAME` and `VENUS_PA_API_TOKEN` in your environment if the gateway needs an app name or a Bearer token. The runner uses the deployment's system prompt and decoding defaults for 500 ms units. Optional `--decode-mode` and `--max-new-speak-tokens` override decoding.

Supply one local video with audio per case, or use 16 kHz mono PCM16 WAV files. Video uses FFmpeg to extract 2 FPS frames and resample audio. End each recording with at least 500 ms of room tone. The runner replays the final audio unit and frame while waiting for the call and reply.

```sh
export VENUS_PA_ENDPOINT='https://example.invalid/inference'
python online_eval.py smoke --bench pa-delegate -- \
  --flashlight-media "$PWD/assets/flashlight.mp4" \
  --taobao-media "$PWD/assets/taobao.mp4"
```

The endpoint must serve the PA tool prompt and return both visible `text` and per-chunk `raw_text`. The smoke test expects one closed delegate with matching arguments. It injects a simulated `<backend>…</backend>` reply after two waiting chunks and checks for spoken confirmation after the receipt, premature confirmation, and duplicate calls. It clears each session at the end. The runner uses a heuristic for Chinese success phrases. It does not execute real phone actions. Each run writes two chunk traces and a `summary.json` under the dispatcher's ignored work directory.

## OmniMMI-PA

Place the official `proactive_alerting.json` and its `videos/` directory under
`assets/benchmark_tree/sources/omnimmi/`. The runner includes the visual PA
prompt, frame selection and context management. No judge service is needed. OmniMMI-PA scoring reads the Realtime-Venus-Omni-1.5 run’s 200 visual traces and the proactive alerting labels. It writes the first-trigger accuracy and one-to-one event micro F1 to `audit.json` in that run’s results directory.
