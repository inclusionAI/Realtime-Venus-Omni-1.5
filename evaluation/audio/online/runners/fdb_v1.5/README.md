# FDB v1.5 online evaluation

Run the examples from `evaluation/` (`cd evaluation` from the repository root).
In `config.json`, set `model` to the merged checkpoint (`../weights/model`) and the dataset in
`bindings.audio_fdb_data_root`. Use the [shared evaluation environment](../../../../README.md#quick-start)
to launch the bundled service. The runner uses the included reference WAV by default.
Set `bindings.audio_fdb_reference_audio` to supply a reference WAV.

```bash
GPU_ID=0 python online_eval.py smoke --config config.json --bench audio/fdb_v1.5 -- --with-server --task user_interruption --sample-ids 1
```

Use `run` without a sample filter for full evaluation. Extract the four
[v1.5 archives](https://drive.google.com/drive/folders/1ReqGkU-oGC1CCm_U9boPqH5jRt0PNJAs)
without renaming or re-encoding the WAVs. The archives contain 498 pairs:
`user_interruption` (1–200), `user_backchannel` (1–98), `talking_to_other` (1–100)
and `background_speech` (1–100). Full inference checks the IDs and audio hashes
for each selected task. Full scoring checks all four tasks and both prediction
files against the release. A single pair is sufficient for `smoke`.

To reuse a running service,
replace `--with-server` with `--server-url URL`. Both input variants run in
one session of the server. Each task has separate `predictions.jsonl` and
`clean_predictions.jsonl` files under `results/smoke/` or `results/full/`.
Using `--limit` with a positive value or `--sample-ids` with `run` writes
diagnostic predictions under `results/partial/`, outside the scored splits.
To replay only the original or clean input, append `--prefix ''` or
`--prefix clean_` respectively. Scoring requires both variants.

Configure [local single-model scoring](../../README.md#local-single-model-scoring)
before running the following command. For the full dataset omit `-- --smoke`.

```bash
CUDA_VISIBLE_DEVICES=0 python online_eval.py score --config config.json --bench audio/fdb_v1.5 -- --smoke
```

Tune `length_penalty` between `0.8` and `1.0` to optimize performance for each task, using lower values to improve interruption handling and higher values to improve response resumption.

- `launch.py` forwards evaluation options to `code/launch.sh`.
- `protocol/config.json` defines the four tasks and streaming defaults. Edit `system_prompt.txt` here.
- `code/` contains the replay client, server manager, backend, and reference audio.
- The bundled service loads the shared Thinker.

Adapted from [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench),
`online_eval/fdb_v1.5`. Changes include the Realtime-Venus-Omni-1.5 entry point, shared Thinker loading,
dependency search order, and local prompt. See [CC BY-NC 4.0](LICENSE) and the
license notices in the bundled source.
