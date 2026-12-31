<div align="center">

# Realtime-Venus-Omni-1.5 评测指南

<p align="center"><a href="README.md">English</a> | <strong>简体中文</strong></p>

[评测结果](../README_ZH.md#评测结果) · [快速开始](#快速开始) · [评测套件](#评测套件) · [Python 命令](docs/benchmarks.md) · [引用](../README_ZH.md#引用)

</div>

## 快速开始

### 1. 安装评测环境

以下示例使用 Linux x86-64、NVIDIA GPU 和 Python 3.11，也支持 Python 3.12。请从仓库根目录开始，进入 `evaluation/` 后再执行本页后续命令，确保 [requirements.txt](requirements.txt) 中的相对路径能正确解析。

```sh
cd evaluation
python3.11 -m venv .venv
source .venv/bin/activate
```

安装 FFmpeg，并确认可以在终端直接运行 `ffmpeg` 和 `ffprobe`。下例使用 CUDA 12.6，请根据驱动版本选择兼容的 [PyTorch 安装包](https://pytorch.org/get-started/previous-versions/#v280)。[依赖版本配置](dependency-overrides.txt) 用于协调模型、Qwen-ASR 和 MiniCPM 媒体工具的版本要求。

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install uv
uv pip install -r requirements.txt --overrides dependency-overrides.txt
```

<details>
<summary>检查 CUDA 和媒体工具，无需加载模型</summary>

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

### 2. 指定模型权重

四套评测共用[同一份模型权重](../README_ZH.md#环境准备)。如果已按主 README 设置 `REALTIME_VENUS_MODEL_PATH`，请保留该值。在新终端中进入 `evaluation/` 后，可用下面的命令指定默认下载目录。若权重放在其他位置，请相应调整路径。

```sh
export REALTIME_VENUS_MODEL_PATH="${REALTIME_VENUS_MODEL_PATH:-$PWD/../weights/model}"
```

该环境变量优先于配置文件中的模型路径。请将它指向直接包含 `config.json`、权重索引和四个权重分片的目录，并保留模型代码、分词器、`assets/` 和 `prompts/` 的相对位置。

### 3. 先跑两道题

[Daily-Omni](omni/offline/docs/offline.md#daily-omni) 在本地评分，无需裁判 API Key。以下命令下载完整数据集，只运行前两题。

```sh
hf download liarliar/Daily-Omni qa.json Videos.tar --repo-type dataset \
  --local-dir omni/offline/data/Daily-Omni
tar -xf omni/offline/data/Daily-Omni/Videos.tar -C omni/offline/data/Daily-Omni

bash run_eval.sh --suite omni-offline --bench dailyomni --limit 2
```

在 `omni/offline/runs/daily_omni/official/first-2/` 下查看 `predictions.jsonl` 和 `scores.json`。去掉 `--limit 2` 即可评测整个数据集。

## 评测套件

点击下表中的指南，准备相应的数据集、运行文件和裁判凭据。执行 `bash run_eval.sh --list` 可查看[启动脚本](run_eval.sh)支持的全部名称。

| 指南 | `--suite` | `--bench` |
| --- | --- | --- |
| [Omni Offline](omni/offline/README.md) | `omni-offline` | `dailyomni`, `worldsense`, `omnivideobench`, `lvomnibench`, `streamingbench`, `ovobench`, `proactivevideoqa`, `omnipro` |
| [Omni Online](omni/online/README.md) | `omni-online` | `interactionbench`, `omniinteract`, `omnilife-text`, `omnilife-speech`, `vispeak`, `omnimmi`, `interactionbench-memory`, `omnivideobench-memory`, `pa-delegate` |
| [Audio Offline](audio/offline/README.md) | `audio-offline` | `mmau`, `mmau-pro`, `mmar`, `mmsu`, `speech-cmmlu` |
| [Audio Online](audio/online/README.md) | `audio-online` | `fdb-v1.5`, `fdb-v3` |

[PA Delegate](omni/online/README.md#pa-delegate-smoke-test) 需要单独检查已部署的服务，运行整套评测时会跳过此项。

### 运行其他评测

```sh
bash run_eval.sh --suite omni-online --bench interactionbench --dry-run
bash run_eval.sh --suite omni-offline --bench ovobench streamingbench --gpus 0,1
bash run_eval.sh --suite audio-offline --bench mmau
bash run_eval.sh --suite audio-online --bench fdb-v3
```

使用 `--bench all` 运行指定套件，使用 `--suite all --bench all` 运行全部四套评测。加上 `--dry-run` 可预览命令，预览时不会运行推理或调用裁判。

| 参数 | 用法 |
| --- | --- |
| `--stage check` | 检查前置条件。在线评测会列出缺少的配置项，不验证文件内容或密钥有效性。 |
| `--stage infer` / `--stage score` | 分开运行推理和评分。两步使用相同的配置和输出目录，评分时可能调用外部裁判。 |
| `--stage smoke` / `--stage score-smoke` | 运行[单卡小样本测试](docs/benchmarks.md#single-device-smoke-test)。在线评分时沿用同一份配置和测试目录，调用裁判可能产生费用。 |
| `--config FILE` | 指定配置文件，覆盖[默认配置](docs/benchmarks.md#configuration)。文件内的相对路径以该配置文件所在目录为准。 |
| `--output-dir DIR` | 为不同权重指定独立的输出目录。部分在线评测还会读取 `bindings` 中的路径。 |
| `--gpus 0,1` | 选择设备。Omni Offline 每张卡启动一个工作进程。 |
| `--window both` | 在 StreamingBench 和 OVO-Bench 上对比[官方窗口和最近 16 秒窗口](omni/offline/docs/streaming.md)。 |

启动脚本默认运行每个任务[支持的阶段](docs/benchmarks.md#scoring)。以下评测还需要额外准备。

- [MMAU-Pro](audio/offline/README.md) 的全量评测使用上游评分器。
- [FDB v1.5](audio/online/README.md#local-single-model-scoring) 默认只做推理。可选的单模型本地评分需要独立的语音识别环境。
- [ProactiveVideoQA](omni/offline/docs/proactive.md#grading) 需要导入已有评分或配置裁判。

### 验证安装

在 `evaluation/` 目录下运行 `python -m unittest discover -s tests` 执行回归测试。如需验证模型权重能否完成推理和评分，请运行 [Daily-Omni 两题测试](#3-先跑两道题)。

## 许可

评测代码采用 [Apache-2.0](LICENSE) 许可。另见[第三方声明](NOTICE)和[图标来源](LEGAL.md)。模型权重和数据集分别遵循各自的发布条款。
