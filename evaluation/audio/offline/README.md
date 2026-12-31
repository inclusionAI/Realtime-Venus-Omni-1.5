# Offline audio evaluation

Use the [shared evaluation environment](../../README.md#quick-start) and a local
Realtime-Venus-Omni-1.5 checkpoint. Run the examples from `evaluation/` (`cd evaluation`
from the repository root). Prepare the public benchmark split before inference.

| Benchmark | `--bench` | Public annotations and media |
| --- | --- | --- |
| MMAU Test Mini | `mmau_test` | [Test Mini](https://huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini) or the [MMAU metadata](https://github.com/Sakshi113/MMAU) with its matching audio |
| MMAU-Pro | `mmau_pro` | [Test Parquet and referenced audio](https://huggingface.co/datasets/gamma-lab-umd/MMAU-Pro) |
| MMAR | `mmar` | [Test JSON and audio](https://huggingface.co/datasets/BoJack/MMAR) |
| MMSU | `mmsu` | [Public Parquet](https://huggingface.co/datasets/ddwang2000/MMSU) |
| Speech C-MMLU | `speech_cmmlu` | [Public spoken split](https://huggingface.co/datasets/TwinkStart/speech-CMMLU) |

## Prepare, run, score

The example uses a local copy of MMAU Test Mini. Use the original release
annotation files in JSON, JSONL, or Parquet format. List Parquet shards for a
single split in order. Embedded audio is extracted to a sibling directory.
For releases with separate audio, `--audio-root` points to the directory
against which the published relative filenames resolve. The shared environment includes PyArrow.

```sh
export REALTIME_VENUS_MODEL_PATH="${REALTIME_VENUS_MODEL_PATH:-$PWD/../weights/model}"
export OUTPUT_DIR="$PWD/runs/audio-offline"
src="$PWD/assets/mmau-test-mini/test_mini.parquet"
labels="$PWD/assets/audio-offline/mmau_test_mini.jsonl"

audio-eval prepare --bench mmau_test --source "$src" --output "$labels"
bash run_eval.sh --suite audio-offline --bench mmau
```

The example writes `mmau.jsonl` and `accuracy.json` under `$OUTPUT_DIR/mmau_test/`. For a scored two-item test, use `audio-eval prepare --limit 2` and give it a
separate annotation file and output directory. The scorer reports exact
multiple-choice accuracy on the supplied split for MMAU Test Mini, MMAR, MMSU
and Speech C-MMLU, matching a single option letter or option text. The scorer
uses sample IDs and requires predictions for the entire supplied split.

Use the upstream scripts for protocol-specific scoring. For MMAU and MMAR,
pass the same public metadata to `score --public-source` and choose a JSON
output. The exported records contain the original metadata and
`model_prediction`. For MMAU-Pro, export the original test split with
`model_output` for the official scorer.

```sh
MMAU_PRO_REPO="$PWD/MMAUPro"
labels_pro="$PWD/assets/audio-offline/mmau_pro.jsonl"
predictions_pro="$OUTPUT_DIR/mmau_pro/mmau_pro.jsonl"
test_parquet_pro="$PWD/assets/mmau-pro/test.parquet"

audio-eval score --bench mmau_pro --labels "$labels_pro" \
  --predictions "$predictions_pro" --public-source "$test_parquet_pro" \
  --output "$OUTPUT_DIR/mmau_pro/scorer_input.parquet"
python "$MMAU_PRO_REPO/evaluate_mmau_pro_comprehensive.py" \
  "$OUTPUT_DIR/mmau_pro/scorer_input.parquet" --model_output_column model_output
```

Set `MMAU_PRO_REPO` to a trusted local checkout of the [MMAU-Pro repository](https://github.com/sonalkum/MMAUPro).
The full evaluator requires the upstream dependencies, judge models and NLTK downloads.

### MMAU-Pro instruction following on an offline machine

For a split containing only `instruction following` rows, use the official
`evaluate_aif_sample` function directly. The adapter loads this function and
its helpers from the unmodified script without running the top-level downloads
or loading the other judges. Use the same source file for preparation and
scoring. This example selects one Start Checker question from the test file
above. Keep the referenced audio under the original dataset directory.

```sh
aif_out="$OUTPUT_DIR/mmau-pro-aif"
aif_src="$aif_out/aif.parquet"
aif_labels="$aif_out/labels.jsonl"
mkdir -p "$aif_out"
python - "$test_parquet_pro" "$aif_src" <<'PY'
import sys
import pyarrow.parquet as pq
rows = pq.read_table(sys.argv[1], filters=[("id", "=", "AIF_0058")])
assert rows.num_rows == 1
pq.write_table(rows, sys.argv[2])
PY
python -m audio_eval prepare --bench mmau_pro --source "$aif_src" \
  --audio-root "$(dirname "$test_parquet_pro")" --output "$aif_labels"
python -m audio_eval run --bench mmau_pro --model_path "$REALTIME_VENUS_MODEL_PATH" \
  --data_file "$aif_labels" --output_dir "$aif_out"
python -m audio_eval score --bench mmau_pro --labels "$aif_labels" \
  --predictions "$aif_out/mmau_pro/mmau_pro.jsonl" --public-source "$aif_src" \
  --aif-evaluator "$MMAU_PRO_REPO/evaluate_mmau_pro_comprehensive.py" \
  --output "$aif_out/mmau_pro/aif.json"
```

`aif.json` records the script SHA-256, sample IDs, per-item results and
`category_results["instruction following"]["success_rate"]` for this subset.
Use the full evaluator above for mixed splits and overall scores.

Only sentence-count rules need NLTK. For these rules, install `nltk` in the
evaluation environment, run `python -m nltk.downloader -d ./nltk_data punkt punkt_tab`
on a connected machine with NLTK installed, then copy that directory to the
offline machine and set `NLTK_DATA` to its absolute path.

## Existing annotations and resume

Each JSONL record requires `WavPath`, a path or list of paths, and may include
`prompt`, `answer`, and `system_prompt`. Relative audio references resolve
against the annotation directory or the supplied `--audio_dir`. The runner
uses the first visible device. Set `CUDA_VISIBLE_DEVICES` to select it.

When no [benchmark or suite configuration](../../docs/benchmarks.md#configuration)
is selected, the launcher reads `audio/offline/config.json` if present. Paths
inside this file resolve relative to `audio/offline/`, so the shared checkpoint's
`model_path` is `../../../weights/model`. Set `sharegpt_dir` there or put the
prepared files in `evaluation/assets/audio-offline/` under the names
`mmau_test_mini.jsonl`, `mmau_pro.jsonl`, `mmar.jsonl`, `mmsu.jsonl` and
`speech_cmmlu.jsonl`. Use `--stage infer` for predictions only. The native
`audio-eval` command accepts `--sharegpt_dir` for multiple tasks or `--data_file`
for one task.

Each task writes its predictions and matching `.metadata.json` under
`runs/audio-offline/` by default. Keep both files and the original inputs for
scoring. Resume and scoring check the ordered annotations and audio contents,
even when the filenames are unchanged. If those inputs change or older predictions
lack a dataset fingerprint, run inference in a fresh output directory.

Adapted from the LlamaFactory offline audio evaluation collection. See LICENSE.
