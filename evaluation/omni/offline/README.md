# Realtime-Venus-Omni-1.5

Official evaluation code for Realtime-Venus-Omni-1.5 on four streaming and four offline video understanding benchmarks.

For audio understanding and spoken QA benchmarks, see the [offline audio suite](../../audio/offline/README.md).

## Quick start

Follow the [environment setup](../../README.md#1-install-the-evaluation-environment) and [prepare Daily-Omni](docs/offline.md#daily-omni). This two-question example scores answers locally without an API key.

```sh
# From the evaluation repository root
bash run_eval.sh --suite omni-offline --bench dailyomni --limit 2
```

Remove `--limit 2` for the full split. For other benchmarks, follow the corresponding setup guide below. ProactiveVideoQA also needs [grading](#grading-and-results).

The launcher reads `omni/offline/config.json` if present and otherwise uses [config.example.json](config.example.json). To customize dataset paths or use the native commands in the setup guides, create a local configuration once.

```sh
cd omni/offline
test -f config.json || cp config.example.json config.json
```

## Benchmarks

Each benchmark links to its dataset and evaluation protocol. Scores are on a 0–100 scale.

| Benchmark | `--bench` | Metric | Realtime-Venus-Omni-1.5 |
| :--- | :--- | :--- | ---: |
| [Daily-Omni](docs/offline.md#daily-omni) | `daily_omni` | Accuracy | 82.0 |
| [WorldSense](docs/offline.md#worldsense) | `worldsense` | Accuracy | 56.5 |
| [OmniVideoBench](docs/offline.md#omnivideobench) | `omnivideobench` | Accuracy | 41.0 |
| [LVOmniBench](docs/offline.md#lvomnibench) | `lvomnibench` | Accuracy | 40.3 |
| [StreamingBench](docs/streaming.md#streamingbench) | `streamingbench` | Per-question accuracy | 72.1 |
| [OVO-Bench](docs/streaming.md#ovo-bench) | `ovobench` | Mean group score | 66.8 |
| [ProactiveVideoQA](docs/proactive.md#proactivevideoqa) | `proactivevideoqa` | PAUC | 46.5 |
| [OmniPro](docs/proactive.md#omnipro) | `omnipro` | Paired accuracy | 35.2 |

StreamingBench and OVO-Bench use the [official context window](docs/streaming.md).

## Run all benchmarks

Once the datasets and [grading](#grading-and-results) are ready, run from the evaluation repository root.

```sh
bash run_eval.sh --suite omni-offline --bench all
```

Append `--gpus 0,1,2,3` to run four workers. Rerun the same command to resume. For inference only, append `--stage infer`.

### Grading and results

Only **ProactiveVideoQA** requires an external judge. [Set `MOONSHOT_API_KEY` or import saved ratings](docs/proactive.md#grading). Use `--stage score` with existing ratings to score locally. Limited runs use their own `first-N/ratings.jsonl`.

To grade a full run manually, use the native commands from `omni/offline/`.

```sh
omni-eval collect --config config.json --bench proactivevideoqa
pv=runs/proactivevideoqa/official
python -m omni_eval.benchmarks.judge --predictions "$pv/predictions.jsonl" \
  --official-script tools/ProactiveVideoQA/pauc/judge_llm_scores_openai.py \
  --output "$pv/ratings.jsonl"

omni-eval score --config config.json --bench proactivevideoqa
```

Find `scores.json` and `predictions.jsonl` in `runs/<benchmark>/<window>/`.
