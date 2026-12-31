# Technical report and figures

[Download the report](Realtime-Venus-Omni-1.5.pdf) · [arXiv record](https://arxiv.org/abs/2612.45903)

The 38-page PDF is an unmodified copy of arXiv:2612.45903v1.

These figures accompany the [project README](../README.md). They come from the technical report by Enzhi Zhou, Jiayi Zhou, Ruixiang Zhao and coauthors, [*Realtime-Venus-Omni-1.5: Faster Responses, Enhanced Streaming Understanding, and Native Tool Use in Full-Duplex Interaction*](https://arxiv.org/pdf/2612.45903). Each PNG is a full-page rendering of the corresponding figure PDF at 2,200 pixels wide. The labels, plotted data and layout are unchanged.

| Figure | Source file in the report | Subject |
| --- | --- | --- |
| [Overview](overview.png) | `video-interaction-full-duplex.pdf` | Video understanding, online interaction and full-duplex speech |
| [Turn-taking](turn-taking.png) | `streaming-chunk-duration.pdf` | One-second and 500 ms decision intervals |
| [System](system.png) | `Venus-loop-omnibus.pdf` | Conversation and background task execution |
| [Memory](memory.png) | `Realtime-Venus-Omni-1.5_Memory_Compact.pdf` | Audio and visual memory selection |
| [Duplex-STL](duplex-stl.png) | `duplex_stl.pdf` | Supervised state transitions in a streaming example |
| [OmniLab testbed](omnilab-testbed.png) | `OmniLab_testbed.pdf` | Physical testbed and device layout from Figure 14 |
| [OmniLab](omnilab.png) | `OmniLab_principle.pdf` | End-to-end measurement from the end of a question to the onset of phone playback |
| [Latency](latency.png) | `fdb-v1-model-latency.pdf` | Mean turn-taking latency on Full-Duplex-Bench v1 |

## Reading the figures

- **Overview.** In the right panel the vertical axis is inverted. A point higher on the chart indicates a shorter delay. The horizontal axis skips 35–55%. Interaction quality averages four Full-Duplex-Bench v1.5 rates with equal weight. These are the response rate for interruptions and the resumption rates for backchannels, speech directed at others and background speech.
- **Turn-taking.** The timeline illustrates when a decision becomes possible. With uniformly distributed question endings, halving the chunk duration reduces the expected wait for the next decision from 500 to 250 ms. This excludes computation, speech synthesis and playback.
- **Latency.** The paper measures mean delay from the end of user speech to the start of the spoken reply on successful smooth turns in Full-Duplex-Bench v1. The authors used an NVIDIA A100. Starred results come from Sage-Interaction, as credited in the report.

## Attribution

The license listed on arXiv for the [technical report](https://arxiv.org/pdf/2612.45903) is [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). This attribution covers the report and its figures. Code, weights and datasets have their own terms.

The [Hugging Face](huggingface-icon.png) and [ModelScope](modelscope-icon.png) icons come from the report’s title page. The README reuses the [Venus logo](../demos/web/images/venus-logo-white.gif) and the [English](../demos/assets/venus-en.png) and [Chinese](../demos/assets/venus-zh.png) demo screenshots from this repository.
