# Realtime-Venus-Omni-1.5 实时对话 Demo

[English](README.md) · **简体中文** · [注册自己的工具](../harness/README_ZH.md#注册自己的工具)

用麦克风、摄像头或音视频文件与 Realtime-Venus-Omni-1.5 实时对话。你可以随时打断它。普通对话无需 API Key。

![Realtime-Venus-Omni-1.5 中文界面](assets/venus-zh.png)

## 启动

在包含 `demos/` 和 `harness/` 的目录执行命令，使用 Python 3.11 或 3.12。GPU 主机需预装版本匹配的 PyTorch、TorchVision 和 TorchAudio，单张 A100 即可运行。

将 `REALTIME_VENUS_MODEL_PATH` 指向可信的完整模型目录，包含合并权重、推理代码和 `assets/`。每个环境只需安装一次。

### 单机

```bash
export REALTIME_VENUS_MODEL_PATH=/path/to/Realtime-Venus-Omni-1.5
bash demos/install.sh
bash demos/start.sh
```

### 远程 GPU

**1. 在服务器启动模型。**

```bash
export REALTIME_VENUS_MODEL_PATH=/path/to/Realtime-Venus-Omni-1.5
bash demos/install.sh model
bash demos/start.sh model --model-port 19325
```

**2. 在本机建立 SSH 隧道。** 将 `user@gpu-host` 换成服务器登录地址，保持终端运行。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:19325:127.0.0.1:19325 user@gpu-host
```

**3. 在本机另开终端启动网页。** 本机无需模型权重或 GPU。

```bash
bash demos/install.sh web
bash demos/start.sh web --model-port 19325 --port 18039
```

## 开始对话

服务就绪后打开 [http://127.0.0.1:18039/](http://127.0.0.1:18039/)，选择「语音」「摄像头」或「上传文件」，再点击开始。上传的音视频最长 10 分钟、最大 200 MB，视频需带音轨。

- **设置**　选择设备、调整播放缓冲或修改助手名称。留空恢复 `Realtime-Venus`。新名称从下一段对话生效。
- **对话记录**　查看助手回复和工具卡片。刷新前可将回复保存为 TXT。
- **结束对话**　每个模型实例同时支持一段对话。切换输入或后端前先结束当前对话。

## 启用工具

委托默认关闭。对话前在右上角 **Agent** 选择后端并确认，即可启用汇率查询、工作日查询和任务委托。

| 后端 | 如何配置 |
| --- | --- |
| Gemini API | 在面板填写模型名和 API Key，或设置 `GEMINI_MODEL`、`GEMINI_API_KEY`。 |
| DeepSeek API | 在面板填写模型名和 API Key，或设置 `DEEPSEEK_MODEL`、`DEEPSEEK_API_KEY`。 |
| Codex | 在网页主机安装 Codex CLI 并运行 `codex login`。默认工作目录为 `~/Venus/Workspace`，可用 `--workspace` 指定专用目录。 |

API 后端处理文本。Codex 可在工作目录内执行命令、修改文件，请使用可信输入并将密钥放在目录外。

**画面共享默认关闭。** 如需让 Codex 看画面，在 **Agent → Codex** 勾选「仅在下一次对话中向 Codex 共享画面」并确认。每个需要画面的任务可从摄像头或上传视频最近 5 秒内每秒取 1 帧，最多 5 帧。结束后再次使用需重新授权。此设置不影响 Realtime-Venus-Omni-1.5 接收视频。

网页主机会在独立临时目录中保存输入帧，任务结束、失败或取消时清理。工作目录中的任务成果会保留。清理不涵盖 Codex 自身的会话记录或服务端留存。

工具卡片用「部分完成」表示已有部分成果。未授权、没有可用画面或文本 API 无法处理视觉请求时显示「未完成」。

展开「可用工具」查看参数。试问「100 美元能换多少人民币？」或「这周六需要补班吗？」。工具卡片会显示调用参数、状态和结果。需要其他查询时，按 [Harness 示例](../harness/README_ZH.md#注册自己的工具) 接入自己的 API。
