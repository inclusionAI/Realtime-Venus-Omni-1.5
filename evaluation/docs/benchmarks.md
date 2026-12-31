# Benchmark commands

Install the [shared environment](../README.md#quick-start) and download the merged
checkpoint. Run the commands below from the directory containing `run_eval.py`.
Each Python entry calls the same runner as `bash run_eval.sh --suite ... --bench ...`.

## Configuration

Set `REALTIME_VENUS_MODEL_PATH` once to override the checkpoint in the configuration.
The launcher reads an explicit `--config FILE` first. Otherwise it looks in
`REALTIME_VENUS_EVAL_CONFIG_DIR` (default `configs/`) for a benchmark file such as
`fdb-v3.json` or `interactionbench-memory.json`, then a suite file named
`online.json`, `audio-offline.json` or `omni-offline.json`.

Next, the launcher checks for `interactionbench.local.json` (standard and Memory)
or `omnilife.local.json` (text and speech) in `evaluation/`. Without a generated
file, these entries and other Omni Online entries use `evaluation/config.json`.
FDB v3 uses `fdbv3.local.json`, FDB v1.5 uses `config.json` and offline
entries use their suite's `config.json`. Each falls back to its example file. Resolve relative data
paths from the configuration file's directory. Keep credentials outside the repository.

## Single-device smoke test

Prepare the data described in the corresponding guide first. Choose a fresh
output directory and add `--stage smoke --gpus 0` to a local model command.

```sh
export REALTIME_VENUS_MODEL_PATH="${REALTIME_VENUS_MODEL_PATH:-$PWD/../weights/model}"
python omni/offline/dailyomni.py --stage smoke --gpus 0 --output-dir work/check-daily
python omni/online/omniinteract.py --stage smoke --gpus 0 --output-dir work/check-interaction
```

The smoke stage runs inference without calling a judge. To check online scoring, use the same configuration and output directory. This step can call a judge and incur charges.

```sh
python omni/online/omniinteract.py --stage score-smoke --output-dir work/check-interaction
```

Keep smoke and full runs in separate directories. The built-in smoke scorer ignores full-run `score_command` overrides. PA Delegate checks both calls and replies during replay. For offline subsets, follow the suite guide to prepare matching labels. Use `--dry-run` to preview commands.

## Scoring

Use `--stage infer` for predictions only. To score a complete run, use
`--stage score` with the same configuration and output directory. The default
runs inference and scoring where supported. MMAU-Pro and FDB v1.5 default to
inference. Use the [MMAU-Pro instructions](../audio/offline/README.md) to score an instruction-following subset or export the full split. For FDB v1.5, set up the [single-model scorer](../audio/online/README.md#local-single-model-scoring) before running the scoring stage. PA Delegate checks a deployed endpoint separately and is excluded from suite-wide runs.

## Audio Online

[Audio Online setup](../audio/online/README.md)

Supply the official recordings. FDB v3 needs GPT-4o access through `OPENAI_API_KEY` for argument judging.

```sh
python audio/online/fdb_v1_5.py
python audio/online/fdb_v3.py
```

## Audio Offline

[Audio Offline setup](../audio/offline/README.md)

Prepare the public labels and audio for each dataset. Four tasks score locally. Export MMAU-Pro predictions for its official scorer.

```sh
python audio/offline/mmar.py
python audio/offline/mmau.py
python audio/offline/mmau_pro.py
python audio/offline/mmsu.py
python audio/offline/speech_cmmlu.py
```

## Omni Online

[Omni Online setup](../omni/online/README.md)

Prepare the media, task annotations, input manifests and bindings. Set [`MOONSHOT_API_KEY`](https://platform.kimi.com/docs/get-api-key) for InteractionBench, OmniInteract, Omni-Life and ViSpeak. OmniInteract also requires the forced aligner. OmniMMI-PA scores locally. For PA Delegate, configure the service endpoint and two media files.

```sh
python omni/online/interactionbench.py --config interactionbench.local.json
python omni/online/omniinteract.py
python omni/online/omnilife_speech.py --config omnilife.local.json
python omni/online/omnilife_text.py --config omnilife.local.json
python omni/online/omnimmi.py
python omni/online/pa_delegate.py
python omni/online/vispeak.py
```

## Memory

[Memory setup](../omni/online/memory/README.md)

Prepare the matching video and question sets. For InteractionBench, follow the [Memory scoring instructions](../omni/online/memory/README.md). OmniVideoBench compares option logits locally.

```sh
python omni/online/memory/interactionbench.py --config interactionbench.local.json
python omni/online/memory/omnivideobench.py
```

## Omni Offline

[Omni Offline setup](../omni/offline/README.md)

Prepare each dataset and its annotations. Only ProactiveVideoQA requires external ratings. Set [`MOONSHOT_API_KEY`](https://platform.kimi.com/docs/get-api-key) or import saved ratings.

```sh
python omni/offline/dailyomni.py
python omni/offline/lvomnibench.py
python omni/offline/omnipro.py
python omni/offline/omnivideobench.py
python omni/offline/ovobench.py
python omni/offline/proactivevideoqa.py
python omni/offline/streamingbench.py
python omni/offline/worldsense.py
```
