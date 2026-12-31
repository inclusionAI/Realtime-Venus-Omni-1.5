<div align="center">

# Realtime-Venus-Omni-1.5 evaluation

<p align="center"><strong>English</strong> | <a href="README_ZH.md">简体中文</a></p>

[Results](../README.md#results) · [Quick start](#quick-start) · [Evaluation suites](#evaluation-suites) · [Python commands](docs/benchmarks.md) · [Citation](../README.md#citation)

</div>

## Quick start

### 1. Install the evaluation environment

Start at the repository root on Linux x86-64 with an NVIDIA GPU. Use Python 3.11 or 3.12. Run all subsequent commands from `evaluation/` so the relative package paths in [requirements.txt](requirements.txt) resolve correctly.

```sh
cd evaluation
python3.11 -m venv .venv
source .venv/bin/activate
```

Install FFmpeg with `ffmpeg` and `ffprobe` on `PATH`. The example below uses CUDA 12.6. Choose a [PyTorch build](https://pytorch.org/get-started/previous-versions/#v280) compatible with your driver. The [dependency overrides](dependency-overrides.txt) reconcile the versions required by the model, Qwen-ASR and MiniCPM media utilities.

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install uv
uv pip install -r requirements.txt --overrides dependency-overrides.txt
```

<details>
<summary>Check CUDA and media tools without loading the model</summary>

```sh
python - <<'PY'
import decord
import torch
import torchaudio
import torchvision

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check the NVIDIA driver and PyTorch build.")
print(f"CUDA device: {torch.cuda.get_device_name(0)}")
print(f"PyTorch {torch.__version__}, Decord {decord.__version__}")
PY
command -v ffmpeg && command -v ffprobe
```

</details>

### 2. Select the checkpoint

All four suites use the [same checkpoint](../README.md#set-up). If you followed the main README, keep `REALTIME_VENUS_MODEL_PATH` set. To reuse the default download from a new shell in `evaluation/`, run the following command. Adjust the path if the model is elsewhere.

```sh
export REALTIME_VENUS_MODEL_PATH="${REALTIME_VENUS_MODEL_PATH:-$PWD/../weights/model}"
```

The variable overrides the configured model path. Point it at the directory containing `config.json`, the weight index and all four shards. Keep the model code, tokenizer, `assets/` and `prompts/` together.

### 3. Run a two-question check

[Daily-Omni](omni/offline/docs/offline.md#daily-omni) scores locally without a judge API key. The download includes the full dataset. Only the first two questions run.

```sh
hf download liarliar/Daily-Omni qa.json Videos.tar --repo-type dataset \
  --local-dir omni/offline/data/Daily-Omni
tar -xf omni/offline/data/Daily-Omni/Videos.tar -C omni/offline/data/Daily-Omni

bash run_eval.sh --suite omni-offline --bench dailyomni --limit 2
```

Read `scores.json` and `predictions.jsonl` in `omni/offline/runs/daily_omni/official/first-2/`. Remove `--limit 2` for the full split.

## Evaluation suites

Follow the guide for your dataset, runtime assets and judge credentials. Use `bash run_eval.sh --list` to see the names accepted by the [launcher](run_eval.sh).

| Guide | `--suite` | `--bench` |
| --- | --- | --- |
| [Omni Offline](omni/offline/README.md) | `omni-offline` | `dailyomni`, `worldsense`, `omnivideobench`, `lvomnibench`, `streamingbench`, `ovobench`, `proactivevideoqa`, `omnipro` |
| [Omni Online](omni/online/README.md) | `omni-online` | `interactionbench`, `omniinteract`, `omnilife-text`, `omnilife-speech`, `vispeak`, `omnimmi`, `interactionbench-memory`, `omnivideobench-memory`, `pa-delegate` |
| [Audio Offline](audio/offline/README.md) | `audio-offline` | `mmau`, `mmau-pro`, `mmar`, `mmsu`, `speech-cmmlu` |
| [Audio Online](audio/online/README.md) | `audio-online` | `fdb-v1.5`, `fdb-v3` |

[PA Delegate](omni/online/README.md#pa-delegate-smoke-test) checks a deployed service separately and is excluded from suite-wide runs.

### Run other benchmarks

```sh
bash run_eval.sh --suite omni-online --bench interactionbench --dry-run
bash run_eval.sh --suite omni-offline --bench ovobench streamingbench --gpus 0,1
bash run_eval.sh --suite audio-offline --bench mmau
bash run_eval.sh --suite audio-online --bench fdb-v3
```

Use `--bench all` for a whole suite or `--suite all --bench all` for all four. Append `--dry-run` to inspect the plan without running inference or calling a judge.

| Option | When to use it |
| --- | --- |
| `--stage check` | Check prerequisites. Online checks flag missing bindings but do not validate files or credentials. |
| `--stage infer` / `--stage score` | Run stages separately with the same configuration and output directory. Scoring may call an external judge. |
| `--stage smoke` / `--stage score-smoke` | Run a [small inference test](docs/benchmarks.md#single-device-smoke-test). For online scoring, reuse the same configuration and test directory. Scoring may incur judge fees. |
| `--config FILE` | Override the [default configuration](docs/benchmarks.md#configuration). Relative paths resolve from the config file’s directory. |
| `--output-dir DIR` | Separate runs by checkpoint. Some online paths also depend on bindings. |
| `--gpus 0,1` | Select devices. Omni Offline uses one worker per GPU. |
| `--window both` | Compare [official and 16-second windows](omni/offline/docs/streaming.md) on StreamingBench and OVO-Bench. |

By default the launcher runs the [available stages](docs/benchmarks.md#scoring). Some benchmarks need additional scoring steps.

- [MMAU-Pro](audio/offline/README.md) uses the upstream scorer for the full split.
- [FDB v1.5](audio/online/README.md#local-single-model-scoring) defaults to inference. Its optional single-model scorer uses a separate speech recognition environment.
- [ProactiveVideoQA](omni/offline/docs/proactive.md#grading) needs saved ratings or a configured judge.

### Verify the installation

Run the regression suite from `evaluation/` with `python -m unittest discover -s tests`.
Use the [Daily-Omni check](#3-run-a-two-question-check) to test
inference and scoring with the checkpoint.

## License

The project’s evaluation code uses [Apache-2.0](LICENSE). See [third-party notices](NOTICE) and [icon credits](LEGAL.md). Model weights and datasets follow their respective release terms.
