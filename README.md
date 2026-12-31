<div align="center">

<img src="demos/web/images/venus-logo-white.gif" width="92" alt="Realtime-Venus-Omni-1.5" />

# Realtime-Venus-Omni-1.5

**Faster responses · Stronger streaming understanding · Native tool use in full-duplex conversations**

Venus Team, Ant Group · Tsinghua University

<p align="center"><strong>English</strong> | <a href="README_ZH.md">简体中文</a></p>

<p align="center">
  <a href="https://realtime-venus.github.io/"><img src="assets/badges/project-page.svg" height="18" alt="Project Page" /></a>
  <a href="https://huggingface.co/inclusionAI/Realtime-Venus-Omni-1.5"><img src="assets/badges/hugging-face.svg" height="18" alt="Realtime-Venus-Omni-1.5 on Hugging Face" /></a>
  <a href="https://www.modelscope.cn/models/inclusionAI/Realtime-Venus-Omni-1.5"><img src="assets/badges/modelscope.svg" height="18" alt="Realtime-Venus-Omni-1.5 on ModelScope" /></a>
  <a href="https://arxiv.org/pdf/2612.45903"><img src="assets/badges/arxiv.svg" height="18" alt="Technical report on arXiv, 2612.45903" /></a>
  <a href="LICENSE" title="Code license: Apache 2.0"><img src="assets/badges/license.svg" height="18" alt="Code license: Apache 2.0" /></a>
</p>

[Highlights](#highlights) · [Quick start](#quick-start) · [Results](#results) · [Evaluation](#evaluation) · [Code Map](#code-map) · [Citation](#citation)

</div>

Realtime-Venus-Omni-1.5 is an upgraded version of Realtime-Venus-Omni (V1) for full-duplex voice and video conversations. Both models have **9B** parameters.

<p align="center">
  <a href="assets/turn-taking.png"><img src="assets/turn-taking.png" width="100%" alt="Turn-taking with 1 s chunks in V1 and 500 ms chunks in V1.5" /></a>
</p>

With **500 ms chunks**, Realtime-Venus-Omni-1.5 makes two turn-taking decisions per second, enabling faster interruption handling and earlier responses.

1. **Faster interruption handling.** When the user interrupts at 6.0 s, the assistant can stop speaking at **6.5 s instead of 7.0 s**.
2. **Earlier responses.** When the user finishes speaking at 7.2 s, the Thinker’s chunk buffering time drops from 800 ms to **300 ms**, allowing it to decide to reply at **7.5 s instead of 8.0 s**.

## Highlights

⚡ **Faster responses.** We reduced the streaming chunk size from 1 s to 500 ms. Mean model-side turn-taking latency fell **56.1%**, from 1.87 s (V1) to **0.82 s** (V1.5). On [Full-Duplex-Bench v1](https://arxiv.org/pdf/2612.45903#page=20), Realtime-Venus-Omni-1.5 ranks among the most responsive full-duplex omni-modal models. In video calls on mobile phones, end-to-end response latency averaged 1.824 s for Realtime-Venus-Omni-1.5 and 1.802 s for Doubao.

👀 **Stronger streaming understanding.** With standard context, Realtime-Venus-Omni-1.5 ranked first among the 9B open-source models evaluated on **7 of 8** [video understanding benchmarks](https://arxiv.org/pdf/2612.45903#page=22). It outperformed Sage-Interaction and GPT-Realtime-2 on all five [online video interaction benchmarks](https://arxiv.org/pdf/2612.45903#page=23) and ranked first among 9B open-source models on **4 of 5**.

🛠️ **Native tool use in full-duplex conversations.** Realtime-Venus-Omni-1.5 can call [tools you register](harness/README.md#register-your-own-tool) directly or delegate longer tasks to a background agent while you keep talking. On [Full-Duplex-Bench v3](https://arxiv.org/pdf/2612.45903#page=25), Realtime-Venus-Omni-1.5 achieves **69% Pass@1** for tool use with streaming speech, ranking first among open-source models and outperforming well-known closed-source models such as GPT-Realtime and Gemini 3.1 Live.

## Quick Start

### 1. Installation

Use Python 3.12 with [matching CUDA builds of PyTorch, TorchVision and TorchAudio](https://pytorch.org/get-started/previous-versions/).

```bash
git clone https://github.com/inclusionAI/Realtime-Venus-Omni-1.5.git
cd Realtime-Venus-Omni-1.5
pip install -r requirements.txt
```

<a name="set-up"></a>

### 2. Download the Checkpoint

We post-trained [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) for full-duplex voice and video conversations to create Realtime-Venus-Omni-1.5.

Download the checkpoint to `./weights/model` from either Hugging Face or ModelScope.

```bash
# Option A · Hugging Face
pip install huggingface_hub==0.36.0
export REALTIME_VENUS_MODEL_PATH="$PWD/weights/model"
hf download inclusionAI/Realtime-Venus-Omni-1.5 \
  --local-dir "$REALTIME_VENUS_MODEL_PATH"
```

```bash
# Option B · ModelScope
pip install modelscope
export REALTIME_VENUS_MODEL_PATH="$PWD/weights/model"
modelscope download --model inclusionAI/Realtime-Venus-Omni-1.5 \
  --local_dir "$REALTIME_VENUS_MODEL_PATH"
```

Already have the checkpoint? Set `REALTIME_VENUS_MODEL_PATH` to its directory. Only use trusted checkpoints, as Transformers runs their Python code.

### 3. Frontend Usage

Try full-duplex video chat, offline video QA, or tool calling with the included audio and video clips.

```bash
# Full-duplex Omni · Alert the user when the water boils
python frontend/Realtime-Venus-Omni-1.5/duplex_omni_chat.py --out runs/omni

# Offline video QA · What was the score before and after the goal?
python frontend/Realtime-Venus-Omni-1.5/offline_chat.py --out runs/offline

# Tool calling · Generate an order tracking request without contacting the carrier
python frontend/Realtime-Venus-Omni-1.5/duplex_fdbv3_chat.py --out runs/order
```

<a name="inspect-duplex-outputs"></a>

Each example saves `transcript.txt` and, when speech is generated, `assistant.wav`. [More examples](frontend/Realtime-Venus-Omni-1.5/README.md)

### 4. Live Web Demo

Use a separate PyTorch environment and keep `REALTIME_VENUS_MODEL_PATH` set to the checkpoint from step 2.

```bash
pip install -r demos/requirements/model.txt -r demos/requirements/web.txt ./harness
bash demos/start.sh
```

Open [http://127.0.0.1:18039](http://127.0.0.1:18039/) and choose **Voice** or **Camera**. No API key is required for chat. [Remote GPU setup](demos/README.md#remote-gpu)

Tools are off by default. [Enabling tools](demos/README.md#enable-tools) can share text with an external provider. Sharing video frames with Codex requires your permission for each conversation. The demo deletes its temporary copies after each task.

## Results

<p align="center">
  <a href="assets/overview.png"><img src="assets/overview.png" width="100%" alt="Video understanding, online video interaction and the trade-off between interaction quality and turn-taking latency" /></a><br />
  <sub><a href="https://arxiv.org/pdf/2612.45903#page=1">Figure 1</a>. Video understanding (left), online video interaction (center), and full-duplex speech (right).</sub>
</p>

<p align="center">
  <a href="assets/latency.png"><img src="assets/latency.png" width="84%" alt="Mean model-side turn-taking latency fell from 1.87 s for Realtime-Venus-Omni (V1) to 0.82 s for Realtime-Venus-Omni-1.5" /></a><br />
  <sub><a href="https://arxiv.org/pdf/2612.45903#page=20">Figure 12</a>. On Full-Duplex-Bench v1, mean model-side turn-taking latency fell from 1.87 s for Realtime-Venus-Omni (V1) to 0.82 s for Realtime-Venus-Omni-1.5. Asterisks mark results from Sage-Interaction.</sub>
</p>

## Evaluation

The [Evaluation Guide](evaluation/README.md) covers environment setup, data preparation, inference, and scoring for the four suites below.

| Suite | Coverage |
| --- | --- |
| [Omni Offline](evaluation/omni/offline/README.md) | StreamingBench, OVO-Bench, ProactiveVideoQA, OmniPro<br>Daily-Omni, WorldSense, OmniVideoBench, LVOmniBench |
| [Omni Online](evaluation/omni/online/README.md) | InteractionBench, OmniInteract, Omni-Life, ViSpeak, OmniMMI-PA, OmniVideoBench |
| [Audio Offline](evaluation/audio/offline/README.md) | MMAU Test Mini, MMAU-Pro, MMAR, MMSU, Speech C-MMLU |
| [Audio Online](evaluation/audio/online/README.md) | Full-Duplex-Bench v1.5 and v3 |

## Code Map

```text
Realtime-Venus-Omni-1.5/
├── frontend/             # Inference scripts and sample clips
│   └── Realtime-Venus-Omni-1.5/
├── demos/                # Live web demo
│   ├── model/            # Model loading and streaming inference
│   ├── server/           # Sessions and media streams
│   ├── web/              # Browser interface
│   ├── requirements/     # Model and web dependencies
│   └── start.sh          # Launch the demo
├── harness/              # Tool calls and task delegation
│   ├── tools/            # Tool registry and built-in tools
│   ├── agents/           # Agent backends
│   └── core/             # Session context and background jobs
├── evaluation/           # Benchmark suites and scoring
│   ├── omni/             # Video understanding and interaction
│   ├── audio/            # Audio understanding and dialogue
│   ├── requirements.txt  # Evaluation dependencies
│   └── run_eval.sh       # Run any evaluation suite
├── assets/               # Technical report and figures
└── requirements.txt      # Inference example dependencies
```

## Citation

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

## License

The source code in this repository is licensed under the [Apache License 2.0](LICENSE) unless otherwise noted. See [NOTICE](NOTICE) for licensing and attribution details on the technical report, figures, and third-party materials.

---

Copyright 2026 The Realtime-Venus Team.<br>
Realtime-Venus-Omni-1.5 is a joint research project of Ant Group’s Venus Team and Tsinghua University.<br>
The content on this page is for research and demonstration purposes only.
