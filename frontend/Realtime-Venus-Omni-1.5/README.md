# Realtime-Venus-Omni-1.5 inference

From the repository root, [install the dependencies](../../README.md#quick-start) and [download the checkpoint](../../README.md#set-up). Video decoding uses FFmpeg. The examples share one checkpoint and use its default system prompts.

## Examples

| Example | Input | What to check |
| --- | --- | --- |
| [Full-duplex Omni](duplex_omni_chat.py) | [Cooking video](cases/speech_in.mp4) | A viewer asks for an alert when the water starts boiling. Compare the alert with the moment the water boils. |
| [Full-duplex Omni · memory](duplex_omni_chat_memory.py) | [Four 90-second videos](#compare-memory-with-fifo) | Compare FIFO and two-tier memory on two spoken and two written questions about the opening scenes. |
| [Offline video QA](offline_chat.py) | [Football match](cases/football.mp4) | After the clip, a Chinese question asks for the scores before and after the goal. The scoreboard changes from 0–0 to 0–1. |
| [Full-duplex audio](duplex_audio_chat.py) | [Road trip](cases/road_trip.wav) | The driver asks for a three-day itinerary, then follows up about rest and meal breaks. Check whether the follow-up keeps the three-day plan in context. |
| [Tool request](duplex_fdbv3_chat.py) | [Order tracking](cases/order.wav) | Inspect the requested operation and order ID. The example does not contact a carrier. |
| [Simulated tool result](duplex_pa_chat.py) | [Flashlight](cases/pa.wav) | A spoken request in Chinese can trigger a simulated success receipt. No device is controlled. |

### Stream a video

The default cooking clip includes a spoken request to let the viewer know when the water boils.

```bash
python frontend/Realtime-Venus-Omni-1.5/duplex_omni_chat.py --out runs/omni
```

To ask a question during playback, pass the video path and use `--text`. The `--text-at` index counts 500 ms chunks from zero. This example asks the question at 12 seconds (chunk 24) and keeps the stadium audio.

```bash
python frontend/Realtime-Venus-Omni-1.5/duplex_omni_chat.py \
  frontend/Realtime-Venus-Omni-1.5/cases/football.mp4 \
  --text "Which team scored the goal, Sevilla or Barcelona?" \
  --text-at 24 --out runs/text
```

### Compare memory with FIFO

Each example runs twice in fresh sessions. FIFO and two-tier memory receive the same video and the same question at 84 seconds (chunk 168). The two spoken questions are part of the MP4 audio. The script displays their transcripts without sending them to the model as text. The two boat-count videos share the same ambient audio and receive the same text question.

| Case | Input | Question |
| --- | --- | --- |
| [Opening color](cases/color90_speech.mp4) | Speech | 视频开头的纯色屏幕是什么颜色？ |
| [Two boats](cases/westlake90.mp4) | Text | 视频刚开始的时候，你看到了几艘木船？简短回答就好。 |
| [One boat](cases/oneboat90.mp4) | Text | 视频刚开始的时候，你看到了几艘木船？简短回答就好。 |
| [Landmark](cases/landmark90_speech.mp4) | Speech | 刚离开码头时，从两艘木船之间的空隙看过去，岸上正中间立着一座什么建筑？ |

The color video starts with four seconds of a solid color, followed by [cooking](cases/speech_in.mp4) and [football](cases/football.mp4) footage. The landmark video uses the [two-boat clip](cases/westlake90.mp4) with a spoken question mixed into its original sound. Both questions use synthesized Mandarin speech.

```bash
# Run all four comparisons
python frontend/Realtime-Venus-Omni-1.5/duplex_omni_chat_memory.py --out runs/omni-memory

# Run only the two boat-count comparisons
python frontend/Realtime-Venus-Omni-1.5/duplex_omni_chat_memory.py --westlake --out runs/westlake
```

The built-in tests use a **30-second window**. FIFO keeps the most recent 30 seconds. Two-tier memory reserves half the media budget for the most recent 15 seconds and half for selected earlier content. Set `--memory-seconds` to customize the window for both methods. Use a checkpoint that supports `prepare(use_memory=True, memory_seconds=30)`.

With your own video, the script uses the checkpoint's default window and runs only two-tier memory. Add `--compare` to run FIFO as well. Use `--memory-seconds` to change the window. For silent videos, supply a question with `--text`. With no video path, `--text` uses the [silent color clip](cases/color90.mp4). The `--text-at` option only changes the timing of text questions.

### Answer a complete audio recording

```bash
python frontend/Realtime-Venus-Omni-1.5/offline_chat.py \
  frontend/Realtime-Venus-Omni-1.5/cases/road_trip.wav --out runs/offline-audio
```

The model listens to the full recording and answers once. The checkpoint splits long answers at sentence or phrase boundaries, synthesizes each segment to completion, and joins the segments with 150 ms of silence. Check `speech_segments` in `result.json` for timing and completion.

Audio input allows up to 1,536 text tokens by default. Use `--max-new-tokens` to change this limit and `--seed` to set the speech sampling seed.

### Ask about the complete video

```bash
python frontend/Realtime-Venus-Omni-1.5/offline_chat.py --out runs/offline
```

### Try voice and tools

```bash
python frontend/Realtime-Venus-Omni-1.5/duplex_audio_chat.py --out runs/trip
python frontend/Realtime-Venus-Omni-1.5/duplex_fdbv3_chat.py --out runs/order
python frontend/Realtime-Venus-Omni-1.5/duplex_pa_chat.py --out runs/assistant
```

## Use your own recording

Pass your recording after the script name. For duplex video, choose a chunk within the video. For offline QA, use `--prompt` to ask a question after the clip.

```bash
python frontend/Realtime-Venus-Omni-1.5/offline_chat.py match.mp4 \
  --prompt "What was the final score shown in the clip?" --out runs/my-match
```

Use `--skip-talker` for text only. Set `--model` to override `REALTIME_VENUS_MODEL_PATH`. If neither is set, the scripts load the checkpoint from `weights/model/` relative to the repository root.

Full-duplex and offline examples use the checkpoint’s `assets/reference/HT_ref_audio.wav` for speech synthesis. For duplex examples, pass `--spk-audio PATH` to use another voice or `--max-tail-tokens N` to change the turn-ending speech budget (default 256 tokens).

Duplex scripts allow 5 seconds for the model to finish responding after the recording ends. The bundled road trip example allows 15 seconds. Use `--tail-seconds` to change this interval.

## Inspect the output

Choose a fresh `--out` directory for each run. All examples save the reply in `transcript.txt` and structured results in `result.json`. When the model produces speech, listen to `assistant.wav`.

**Offline QA** returns one answer for the whole recording. **Duplex** runs also save the traces below.

| File | What to check |
| --- | --- |
| `chunks.jsonl` | Each 500 ms decision to listen, speak, or request a tool. Use `t_start_s` to locate it in the replay. |
| `harness_events.jsonl`, `thinker_raw.jsonl` | Match a tool request in `result.json` under `delegates` to its events and tokens by chunk index. |
| `speech_trace.json` | Speech tokens when the Talker is enabled. |

For duplex audio, `audio_seconds` counts generated speech before interruptions trim it. `timeline_seconds` measures the saved audio, including silence. See `playback` for each turn’s start and end times.

**Memory comparisons** save the question, input type (`speech` or `text`), reference answer and both model answers in `<out>/comparison.json` for the built-in cases. Each built-in test has its own directory (`color/`, `boats_a/`, `boats_b/`, or `landmark/`) with the two-tier run at its root and the baseline in `fifo/`. Check each run's `memory.json` for token counts. For a custom video, `--compare` writes both runs directly under `<out>/` and `<out>/fifo/` without a reference answer.

To connect your own tools, see the [Harness guide](../../harness/README.md).

[Sample sources and terms](../../NOTICE)
