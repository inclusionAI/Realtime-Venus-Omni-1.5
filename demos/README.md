# Realtime-Venus-Omni-1.5 Web Demo

**English** · [简体中文](README_ZH.md) · [Register your own tool](../harness/README.md#register-your-own-tool)

Talk to Realtime-Venus-Omni-1.5 using a microphone, camera or recording. You can interrupt it while it speaks. Ordinary conversation needs no API key.

![Realtime-Venus-Omni-1.5 in English](assets/venus-en.png)

## Start the demo

Run the commands from the directory containing `demos/` and `harness/` with Python 3.11 or 3.12. Install compatible builds of PyTorch, TorchVision and TorchAudio on the GPU host. A single A100 is sufficient.

Set `REALTIME_VENUS_MODEL_PATH` to a trusted model directory containing the merged weights, inference code and `assets/`. Install dependencies once per environment.

### Single machine

```bash
export REALTIME_VENUS_MODEL_PATH=/path/to/Realtime-Venus-Omni-1.5
bash demos/install.sh
bash demos/start.sh
```

### Remote GPU

**1. Start the model on the server.**

```bash
export REALTIME_VENUS_MODEL_PATH=/path/to/Realtime-Venus-Omni-1.5
bash demos/install.sh model
bash demos/start.sh model --model-port 19325
```

**2. Open an SSH tunnel on your computer.** Replace `user@gpu-host` with your SSH destination and keep this terminal open.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:19325:127.0.0.1:19325 user@gpu-host
```

**3. Start the web service in another local terminal.** Your computer needs no model weights or GPU.

```bash
bash demos/install.sh web
bash demos/start.sh web --model-port 19325 --port 18039
```

## Start a conversation

Open [http://127.0.0.1:18039/](http://127.0.0.1:18039/) when the service is ready. Select **Voice**, **Camera** or **Upload** and start the conversation. Recordings can be up to 10 minutes and 200 MB. Videos need an audio track.

- **Settings** lets you select devices, adjust the playback buffer and rename the assistant. Clear the name to restore `Realtime-Venus`. Changes take effect in the next conversation.
- **Conversation history** shows replies and tool cards. Save replies as a TXT file before reloading.
- **End conversation** before changing inputs or backends. Each model instance serves one conversation at a time.

## Enable tools

Tools are off by default. Before starting a conversation, select a backend under **Agent** at the top right and confirm to enable currency conversion, workday queries and task delegation.

| Backend | Setup |
| --- | --- |
| Gemini API | Enter a model and API key in the panel or set `GEMINI_MODEL` and `GEMINI_API_KEY`. |
| DeepSeek API | Enter a model and API key in the panel or set `DEEPSEEK_MODEL` and `DEEPSEEK_API_KEY`. |
| Codex | Install the Codex CLI on the web host and run `codex login`. The default workspace is `~/Venus/Workspace`. Use `--workspace` to choose a dedicated directory. |

The API backends handle text. Codex can run commands and edit files in the workspace. Use trusted inputs and keep credentials outside that directory.

**Frame sharing is off by default.** Under **Agent → Codex**, select **Share frames with Codex for the next conversation only** and confirm. Each visual task can share up to five frames from the last five seconds of camera or uploaded video, sampled once per second. A new conversation requires a new grant. This setting does not affect video input to Realtime-Venus-Omni-1.5.

The web host stores input frames in a temporary directory per task and removes them on completion, failure or cancellation. Generated files stay in the workspace. This cleanup does not cover Codex conversation history or provider retention.

Tool cards show **Partially completed** for partial results and **Not completed** when sharing is off, no frame is available or a text API cannot process the visual request.

Expand **Available tools** to see parameters. Try “How much is 100 US dollars in Chinese yuan?” or “Is this Saturday a makeup workday in mainland China?” Tool cards show arguments, status and results. Follow the [Harness example](../harness/README.md#register-your-own-tool) to connect your own API.
