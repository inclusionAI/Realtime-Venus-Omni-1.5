# ProactiveVideoQA and OmniPro

Run the commands from `omni/offline/` with the [example configuration](../config.example.json).
Both benchmarks use FFmpeg and FFprobe. Only ProactiveVideoQA needs a text judge.

## ProactiveVideoQA

Download the [four subsets](https://huggingface.co/datasets/wangyueqian/ProactiveVideoQA/tree/main)
and the [official grading rubric](https://github.com/yellow-binary-tree/ProactiveVideoQA/blob/6fe9a3338b3dd02d15a657d293c02986afb91bf1/pauc/judge_llm_scores_openai.py).
Each subset should contain `anno.json` and `videos/` after extraction.

```sh
hf download wangyueqian/ProactiveVideoQA --repo-type dataset \
  --revision 7f59bce2a6cdf40b8a895767aac7a52a92136c5f \
  --include '*/anno.json' '*/videos.zip' --local-dir data/ProactiveVideoQA
for subset in WEB EGO TV VAD; do
  dir="data/ProactiveVideoQA/$subset"
  unzip -qn "$dir/videos.zip" -d "$dir"
done
curl -fL --create-dirs -o tools/ProactiveVideoQA/pauc/judge_llm_scores_openai.py \
  https://raw.githubusercontent.com/yellow-binary-tree/ProactiveVideoQA/6fe9a3338b3dd02d15a657d293c02986afb91bf1/pauc/judge_llm_scores_openai.py
omni-eval check --config config.json --bench proactivevideoqa
```

The [offline protocol](https://arxiv.org/html/2507.09313v2#S6) evaluates each window independently.

| Subset | Questions | Window | FPS |
| :--- | ---: | ---: | ---: |
| WEB | 500 | 2 s | 2 |
| EGO | 326 | 5 s | 1 |
| TV | 500 | 5 s | 1 |
| VAD | 101 | 5 s | 1 |

Frames retain their aspect ratio at a target area of 448 × 448. At 2 FPS, two frames precede
each one-second audio segment. If the first response contains `yes` (case-insensitive), the
model answers the question using the same window. Both calls use greedy decoding with a
256-token limit. The answer timestamp is the end of the window.

```sh
omni-eval run --config config.json --bench proactivevideoqa
omni-eval collect --config config.json --bench proactivevideoqa
```

### Grading

**API.** Set [`MOONSHOT_API_KEY`](https://platform.kimi.com/docs/get-api-key) in the grading shell.
The official `kimi-k3` model receives the grading rubric, question, reference
answer and predicted text at `temperature=1.0`. No media is sent.
Rerun the same command to resume grading. Use a fresh ratings file for a
different rubric or judge configuration.

```sh
pv=runs/proactivevideoqa/official
python -m omni_eval.benchmarks.judge --predictions "$pv/predictions.jsonl" \
  --official-script tools/ProactiveVideoQA/pauc/judge_llm_scores_openai.py \
  --output "$pv/ratings.jsonl"
```

**Offline.** Export text requests locally, grade each request's `messages` and save one
JSON object per line in `ratings.jsonl` with the original `id` and an integer `rating`
of 1, 2 or 3. Missing or duplicate ratings fail validation.

```sh
pv=runs/proactivevideoqa/official
python -m omni_eval.benchmarks.judge --predictions "$pv/predictions.jsonl" \
  --official-script tools/ProactiveVideoQA/pauc/judge_llm_scores_openai.py \
  --export "$pv/requests.jsonl"
```

**Score.** After grading, run the following command.

```sh
omni-eval score --config config.json --bench proactivevideoqa
```

Within each reply span, distinct replies extend the cumulative answer. PAUC uses the
resulting 0–2 score curve with initial value 0.5 and timing weight 0.5. A turn without
a reply receives 25 on the 100-point scale. Average over turns within each subset, then
weight the four subsets equally. Scores can vary with the judge.

## OmniPro

We use [OmniPro's offline Probe evaluation](https://github.com/RuixiangZhao/OmniPro).
Download the [annotations and videos](https://huggingface.co/datasets/RuixiangZhao/OmniPro/tree/main)
and the [prompt and answer parser](https://github.com/RuixiangZhao/OmniPro/blob/7c72e8117f180bf9a22320c1dc2c005bbe4c4a0f/utils/prompts.py)
used during inference.

```sh
hf download RuixiangZhao/OmniPro --repo-type dataset \
  --revision d88234c368d02ef8ceeefd840dca33116b9da7a8 \
  --include 'benchmark.json' 'raw_videos/*.mp4' --local-dir data/OmniPro
curl -fL --create-dirs -o tools/OmniPro/utils/prompts.py \
  https://raw.githubusercontent.com/RuixiangZhao/OmniPro/7c72e8117f180bf9a22320c1dc2c005bbe4c4a0f/utils/prompts.py
python scripts/prepare_omnipro.py
omni-eval check --config config.json --bench omnipro
```

The [preparation script](../scripts/prepare_omnipro.py) generates
`data/OmniPro/probe_times.json` with the 15,071 probe times and option order for the
2,700 samples. If the dataset is stored elsewhere, pass its root to the script and set
`root` and `options.probe_times` in `config.json`.

```sh
omni-eval run --config config.json --bench omnipro
omni-eval score --config config.json --bench omnipro
```

Each input includes only the video prefix up to the integer probe second, sampled at
1 FPS with a 128-frame cap and audio when available. The input budget is 25,600 tokens.
The model generates up to 512 tokens without an extra system message.

An event counts as correct only when both probes are correct, including any required
position or count. Event narration and sequential step instruction use a post-event
probe only. The overall score averages event accuracy equally across the nine tasks.
