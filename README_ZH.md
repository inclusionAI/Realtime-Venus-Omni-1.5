<div align="center">

<img src="demos/web/images/venus-logo-white.gif" width="92" alt="Realtime-Venus-Omni-1.5" />

# Realtime-Venus-Omni-1.5

**更快的响应 · 更强的流式理解 · 全双工交互中的原生工具调用**

蚂蚁集团 Venus 团队 · 清华大学

<p align="center"><a href="README.md">English</a> | <strong>简体中文</strong></p>

<p align="center">
  <a href="https://realtime-venus.github.io/"><img src="assets/badges/project-page.svg" height="18" alt="项目主页" /></a>
  <a href="https://huggingface.co/inclusionAI/Realtime-Venus-Omni-1.5"><img src="assets/badges/hugging-face.svg" height="18" alt="Hugging Face 上的 Realtime-Venus-Omni-1.5" /></a>
  <a href="https://www.modelscope.cn/models/inclusionAI/Realtime-Venus-Omni-1.5"><img src="assets/badges/modelscope.svg" height="18" alt="ModelScope 上的 Realtime-Venus-Omni-1.5" /></a>
  <a href="https://arxiv.org/pdf/2612.45903"><img src="assets/badges/arxiv.svg" height="18" alt="arXiv 技术报告 2612.45903" /></a>
  <a href="LICENSE" title="代码许可：Apache 2.0"><img src="assets/badges/license.svg" height="18" alt="代码许可：Apache 2.0" /></a>
</p>

[核心亮点](#核心亮点) · [快速开始](#快速开始) · [评测结果](#评测结果) · [运行评测](#运行评测) · [目录结构](#目录结构) · [引用](#引用)

</div>

Realtime-Venus-Omni-1.5 是 Realtime-Venus-Omni（V1）的升级版，保持 **9B** 参数量不变，进一步优化了全双工语音和视频对话体验。

<p align="center">
  <a href="assets/turn-taking.png"><img src="assets/turn-taking.png" width="100%" alt="V1 的 1 秒分块与 V1.5 的 500 毫秒分块下，助手停止说话与接话的时机对比" /></a>
</p>

采用 **500 毫秒分块**后，Realtime-Venus-Omni-1.5 每秒可进行两次对话轮次决策，能够更快响应打断、更早接话。

1. **更快响应打断。** 当用户在第 6.0 秒打断助手时，助手最早停下的时刻从 **7.0 秒提前至 6.5 秒**。
2. **更早接话。** 当用户在第 7.2 秒说完时，Thinker 等待音频块填满的时间从 800 毫秒缩短至 **300 毫秒**，最早接话决策时刻从 **8.0 秒提前至 7.5 秒**。

## 核心亮点

⚡ **更快的响应**　流式分块从 1 秒缩短至 500 毫秒，模型侧平均接话时延从上一代的 1.87 秒降至 **0.82 秒**，缩短 **56.1%**，在 [Full-Duplex-Bench v1](https://arxiv.org/pdf/2612.45903#page=20) 参评的 Omni 全双工模型中响应时间领先。手机视频对话实测中，平均端到端响应时延为 1.824 秒，与豆包的 1.802 秒相当。

👀 **更强的流式理解**　在标准上下文下，Realtime-Venus-Omni-1.5 在 [8 项视频理解基准](https://arxiv.org/pdf/2612.45903#page=22)中的 **7 项**位列同尺寸（9B）开源模型第一。在 [5 项在线视频交互基准](https://arxiv.org/pdf/2612.45903#page=23)上，得分均超过 Sage-Interaction 和 GPT-Realtime-2，其中 **4 项**位列同尺寸开源模型第一。

🛠️ **全双工交互中的原生工具调用**　模型可以直接调用[你注册的工具](harness/README_ZH.md#注册自己的工具)，也可以把耗时任务交给后台智能体，同时继续与你对话。在 [Full-Duplex-Bench v3](https://arxiv.org/pdf/2612.45903#page=25) 中，流式语音工具调用首次成功率（Pass@1）达到 **69%**，开源模型第一，并超过 GPT-Realtime、Gemini 3.1 Live 等知名闭源模型。

## 快速开始

### 1. 安装依赖

准备 Python 3.12 和[匹配的 CUDA 版 PyTorch、TorchVision、TorchAudio](https://pytorch.org/get-started/previous-versions/)。

```bash
git clone https://github.com/inclusionAI/Realtime-Venus-Omni-1.5.git
cd Realtime-Venus-Omni-1.5
pip install -r requirements.txt
```

<a name="环境准备"></a>

### 2. 下载模型权重

我们以 [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) 为基础，针对全双工语音和视频对话进行了后训练。

任选 Hugging Face 或 ModelScope，将模型权重下载到 `./weights/model`。

```bash
# 方式一 · Hugging Face
pip install huggingface_hub==0.36.0
export REALTIME_VENUS_MODEL_PATH="$PWD/weights/model"
hf download inclusionAI/Realtime-Venus-Omni-1.5 \
  --local-dir "$REALTIME_VENUS_MODEL_PATH"
```

```bash
# 方式二 · ModelScope
pip install modelscope
export REALTIME_VENUS_MODEL_PATH="$PWD/weights/model"
modelscope download --model inclusionAI/Realtime-Venus-Omni-1.5 \
  --local_dir "$REALTIME_VENUS_MODEL_PATH"
```

已有权重可直接将 `REALTIME_VENUS_MODEL_PATH` 指向模型目录。Transformers 会执行随权重提供的 Python 代码，请使用可信来源。

### 3. 前端推理示例

任选一条命令，用仓库自带的音视频样本体验全双工对话、离线视频问答或工具调用。

```bash
# 全双工音视频对话 · 水开时提醒用户
python frontend/Realtime-Venus-Omni-1.5/duplex_omni_chat.py --out runs/omni

# 离线视频问答 · 进球前后的比分分别是多少？
python frontend/Realtime-Venus-Omni-1.5/offline_chat.py --out runs/offline

# 工具调用 · 生成查单请求，不连接物流服务
python frontend/Realtime-Venus-Omni-1.5/duplex_fdbv3_chat.py --out runs/order
```

<a name="查看双工输出"></a>

文字回复保存在 `transcript.txt`，生成的语音保存在 `assistant.wav`。[更多示例](frontend/Realtime-Venus-Omni-1.5/README.md)

### 4. 网页实时演示

请使用独立的 PyTorch 环境，沿用第 2 步设置的 `REALTIME_VENUS_MODEL_PATH`。

```bash
pip install -r demos/requirements/model.txt -r demos/requirements/web.txt ./harness
bash demos/start.sh
```

打开 [http://127.0.0.1:18039](http://127.0.0.1:18039/)，选择「语音」或「摄像头」开始对话，无需 API 密钥。[远程 GPU 部署](demos/README_ZH.md#远程-gpu)

工具默认关闭。[启用工具](demos/README_ZH.md#启用工具)后，文本可能发送给外部服务商。向 Codex 共享画面需每次对话单独授权。任务结束后，演示服务会删除本地临时副本。

## 评测结果

<p align="center">
  <a href="assets/overview.png"><img src="assets/overview.png" width="100%" alt="视频理解、在线视频交互，以及交互质量与接话时延的对比" /></a><br />
  <sub><a href="https://arxiv.org/pdf/2612.45903#page=1">图 1</a>　视频理解（左）、在线视频交互（中）和全双工语音交互（右）。</sub>
</p>

<p align="center">
  <a href="assets/latency.png"><img src="assets/latency.png" width="84%" alt="Realtime-Venus-Omni（V1）的模型侧平均接话时延为 1.87 秒，Realtime-Venus-Omni-1.5 为 0.82 秒" /></a><br />
  <sub><a href="https://arxiv.org/pdf/2612.45903#page=20">图 12</a>　在 Full-Duplex-Bench v1 上，模型侧平均接话时延从 Realtime-Venus-Omni（V1）的 1.87 秒降至 Realtime-Venus-Omni-1.5 的 0.82 秒。星号标注的结果来自 Sage-Interaction。</sub>
</p>

## 运行评测

[评测指南](evaluation/README_ZH.md)介绍了以下四套评测的环境配置、数据准备、模型推理和评分流程。

| 评测套件 | 覆盖数据集 |
| --- | --- |
| [Omni Offline](evaluation/omni/offline/README.md) | StreamingBench、OVO-Bench、ProactiveVideoQA、OmniPro<br>Daily-Omni、WorldSense、OmniVideoBench、LVOmniBench |
| [Omni Online](evaluation/omni/online/README.md) | InteractionBench、OmniInteract、Omni-Life、ViSpeak、OmniMMI-PA、OmniVideoBench |
| [Audio Offline](evaluation/audio/offline/README.md) | MMAU Test Mini、MMAU-Pro、MMAR、MMSU、Speech C-MMLU |
| [Audio Online](evaluation/audio/online/README.md) | Full-Duplex-Bench v1.5 和 v3 |

## 目录结构

```text
Realtime-Venus-Omni-1.5/
├── frontend/             # 推理脚本和示例音视频
│   └── Realtime-Venus-Omni-1.5/
├── demos/                # 实时对话网页演示
│   ├── model/            # 模型加载与流式推理
│   ├── server/           # 会话管理与音视频传输
│   ├── web/              # 浏览器界面
│   ├── requirements/     # 模型服务与网页服务依赖
│   └── start.sh          # 启动网页演示
├── harness/              # 工具调用与任务委派
│   ├── tools/            # 工具注册与内置工具
│   ├── agents/           # 智能体后端
│   └── core/             # 会话上下文与后台任务
├── evaluation/           # 评测与评分
│   ├── omni/             # 视频理解与交互
│   ├── audio/            # 音频理解与对话
│   ├── requirements.txt  # 评测依赖
│   └── run_eval.sh       # 统一评测入口
├── assets/               # 技术报告与配图
└── requirements.txt      # 推理示例依赖
```

## 引用

```bibtex
@misc{venus2026realtimeomni15,
  title         = {{Realtime-Venus-Omni-1.5}: Faster Responses, Enhanced Streaming Understanding, and Native Tool Use in Full-Duplex Interaction},
  author        = {Zhou, Enzhi and Zhou, Jiayi and Zhao, Ruixiang and Yang, Yuandong and
                   Wu, Jiangkai and Wu, Jincenzi and Wang, Hualei and Sun, Renhe and
                   Shi, Wuxuan and Liu, Zihang and Lin, Junan and Zhang, Changhao and
                   Zhang, Yongshuo and Yu, Nanjun and Ying, Yuqian and Xie, Yongxiang and
                   Wang, Zitong and Sun, Bowen and Shi, Kexin and Qu, Chenfan and
                   Niu, Tong and Liu, Jingjing and Lin, Jinzhen and Fan, Dong and
                   Chu, Hengshuo and Chen, Yuhui and Liu, Jian and Huang, Yuge and
                   Xing, Junliang and Wang, Yuntao and Wang, Weiqiang and Liu, Yanmei and
                   Yu, Chun and Shi, Yuanchun},
  year          = {2026},
  eprint        = {2612.45903},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/pdf/2612.45903}
}
```

## 许可证

除另有说明外，本仓库的源代码采用 [Apache License 2.0](LICENSE)。技术报告、图表和第三方材料的许可与署名信息见 [NOTICE](NOTICE)。

---

Copyright 2026 The Realtime-Venus Team.<br>
Realtime-Venus-Omni-1.5 is a joint research project of Ant Group’s Venus Team and Tsinghua University.<br>
The content on this page is for research and demonstration purposes only.
