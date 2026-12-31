# Memory

Both profiles use 2 FPS and 500 ms Duplex units. They retain the most recent 6 seconds of media and allocate a separate history budget equivalent to 6 seconds. The structure budget is 24 chunks.

| Profile | Protocol |
| --- | --- |
| `memory/interactionbench` | Visual input, token-level eviction in the second tier, attached answer text archived at chunk eviction. Kimi K3 with the v2 grading prompt. |
| `memory/omnivideobench` | Native Whisper KV, observe in listen mode, score A–D option logits after the video. The second-tier eviction score is frozen on admission. |

## Configure and run

Run these commands from `evaluation/` after following the [environment setup](../../../README.md#quick-start). Set `REALTIME_VENUS_MODEL_PATH` to your local merged checkpoint. The evaluation package includes the streaming, cache and media helpers for both profiles.

### Prepare InteractionBench Memory

Follow the [InteractionBench preparation steps](../README.md#prepare-interactionbench) once for both profiles. The generated `interactionbench.local.json` points to separate 2 FPS catalogs for the standard and Memory windows. For scoring, set [`MOONSHOT_API_KEY`](https://platform.kimi.com/docs/get-api-key) in your shell. Inference can run without the judge.

### Prepare OmniVideoBench Memory

Use the original [OmniVideoBench release](https://huggingface.co/datasets/NJU-LINK/OmniVideoBench) with `data.json` and local `videos/video_*.mp4` files. The preparation command checks the annotation digest, video durations and audio start times. It writes a new cohort file for 628 videos and 1,000 questions.

```sh
python omni/online/memory/omnivideobench/code/prepare_cohort.py \
  --dataset assets/OmniVideoBench --output assets/omnivideobench-memory.json
test -f config.json || cp online.config.example.json config.json
```

Add `"memory_ovb_cohort": "assets/omnivideobench-memory.json"` to the top-level `bindings` object of `config.json`. Paths resolve relative to the configuration file. This profile uses local option logits and needs no judge credentials.

```sh
python online_eval.py check --config interactionbench.local.json --bench memory/interactionbench
python online_eval.py check --config config.json --bench memory/omnivideobench
```

### Score a smoke run

Use a fresh output directory and pass it to both stages. The first stage needs the model and media. The second uses the verified predictions in that directory.

```sh
python omni/online/memory/interactionbench.py --config interactionbench.local.json --stage smoke --limit 2 --gpus 0 --output-dir runs/memory-ib
python omni/online/memory/interactionbench.py --config interactionbench.local.json --stage score-smoke --output-dir runs/memory-ib
python omni/online/memory/omnivideobench.py --config config.json --stage smoke --gpus 0 --output-dir runs/memory-ovb
python omni/online/memory/omnivideobench.py --config config.json --stage score-smoke --output-dir runs/memory-ovb
```

Both commands for scoring print the sample count and metrics and write `SMOKE_SCORE.json` with `scope` set to `smoke`. These scores describe only the selected samples. Use `--stage score` for full runs.

- InteractionBench selects two short items by default. Use `--limit 1` for a single item or `--limit 4` to cover A, B and C and check answer archival on a long item. The full run always performs its own archival check. The smoke report is under `memory-interactionbench/source/` in the output directory.
- OmniVideoBench scores all questions on the single video specified by the cohort’s `smoke` list. It chooses the largest option logit locally. The smoke report is under `memory-omnivideobench/results/` in the output directory.

### Full runs

Use fresh output directories. Select one or more physical device IDs with `--gpus`. The OmniVideoBench launcher distributes its 16 groups of videos across the available selected devices.

```sh
bash run_eval.sh --suite omni-online --bench interactionbench-memory \
  --config interactionbench.local.json --stage all --gpus 0 --output-dir runs/full-memory-ib
bash run_eval.sh --suite omni-online --bench omnivideobench-memory \
  --config config.json --stage all --gpus 0 --output-dir runs/full-memory-ovb
```

InteractionBench writes predictions and scores to `memory-interactionbench/source/` under the output directory. Confirm that both `INFERENCE_COMPLETE.json` and `SCORE_COMPLETE.json` exist before reporting a full result. If inference skips items, it writes `INFERENCE_PARTIAL.json` and allows scoring to continue. Scoring saves the available results and `SCORE_PARTIAL.json`, then exits with a nonzero status. Schedulers should check the exit status of `--stage score` or `--stage all`. The optional `INTERACTION_MEMORY_SMOKE_ITEM` selects the long catalog item used to verify answer archival.

OmniVideoBench writes logits and summary metrics to `memory-omnivideobench/results/`. The scorer uses the same cohort for inference and scoring. It reports accuracy over all 1,000 questions and separately over the 655 early-audio and 527 early-visual questions. Each subset requires all annotated evidence for its modality to end at least 19 seconds before the video ends. The two subsets can overlap.
