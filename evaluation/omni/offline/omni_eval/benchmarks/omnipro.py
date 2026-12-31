"""OmniPro offline Probe evaluation with causal video prefixes."""

import hashlib
import importlib.util
import json
import random
import subprocess
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean

CHOICE_TASKS = {"event_narration", "sequential_step_instruction"}
COUNT_TASKS = {"cumulative_counting", "dedup_counting"}
TASKS = (
    CHOICE_TASKS
    | COUNT_TASKS
    | {
        "explicit_target_grounding",
        "snapshot_counting",
        "realtime_state_monitor",
        "instant_event_alert",
        "semantic_condition_alert",
    }
)
POST_OFFSETS = {
    "explicit_target_grounding": [0],
    "snapshot_counting": [1],
    "sequential_step_instruction": [2],
}


def _plan(item, seed, replay):
    """Use replayed timestamps if supplied, stable task-dependent offsets otherwise."""
    task = item["task"]
    if task not in TASKS:
        raise ValueError(f"Unsupported Probe task {task}")
    # Process-independent seed, including across distributed workers.
    rng = random.Random(f"{seed}:{item['id']}")
    n = len(item["ground_truth"])
    if not n or item["duration"] < 1:
        raise ValueError(f"Missing events or invalid duration: {item['id']}")
    choices = None
    if task in CHOICE_TASKS:
        choices = rng.sample(range(n), n)
        if replay and "order" in replay:
            choices = replay["order"]
        if sorted(choices) != list(range(n)):
            raise ValueError(f"Invalid option permutation: {item['id']}")
    before = [-5] if task == "semantic_condition_alert" else [-5, -4, -3, -2]
    offsets = {"post": POST_OFFSETS.get(task, [0, 1, 2, 3])}
    if task not in CHOICE_TASKS:
        offsets = {"pre": before, **offsets}
    probes = []
    for idx, event in enumerate(item["ground_truth"]):
        for kind, candidates in offsets.items():
            if replay is not None:
                t = float(replay[str(idx)][kind])
                if not 1 <= t <= item["duration"]:
                    raise ValueError(f"Invalid replay time for {item['id']}: {idx} {kind}")
            else:
                t = min(
                    item["duration"], max(1, event["trigger_time_sec"] + rng.choice(candidates))
                )
            probes.append({"gt_idx": idx, "probe_type": kind, "time_sec": t})
    return {"order": choices, "probes": probes}


def _read_replay(path):
    if path.suffix != ".jsonl":
        return json.loads(path.read_text(encoding="utf-8"))
    replay = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            sid = str(row["id"])
            if sid in replay:
                raise ValueError(f"Duplicate replay ID: {sid}")
            entry = replay[sid] = {}
            if row.get("order") is not None:
                entry["order"] = row["order"]
            for probe in row["predictions"]:
                times = entry.setdefault(str(probe["gt_idx"]), {})
                if probe["probe_type"] in times:
                    raise ValueError(f"Duplicate replay probe: {sid}")
                times[probe["probe_type"]] = probe["time_sec"]
    return replay


def samples(root: Path, options: dict, window: str):
    labels = json.loads((root / "data" / "benchmark.json").read_text(encoding="utf-8"))
    replay = None
    if options.get("probe_times"):
        replay = _read_replay(Path(options["probe_times"]))
    if not options.get("prompts"):
        raise ValueError(
            "Specify options.prompts for the official Probe prompt module (docs/proactive.md)"
        )
    digest = hashlib.sha256(Path(options["prompts"]).read_bytes()).hexdigest()
    for item in labels:
        sid = str(item["id"])
        video = Path(item.get("video_path") or (item["video_id"] + ".mp4")).name
        item.pop("video_path", None)
        yield {
            **item,
            "id": sid,
            "video": str(root / "raw_videos" / video),
            "prompt_sha256": digest,
            **_plan(item, options.get("seed", 42), None if replay is None else replay[sid]),
        }


@lru_cache(maxsize=1)
def _prompts(path, digest):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError("Probe prompts changed during the run")
    spec = importlib.util.spec_from_file_location("_probe_prompts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _generate(model, clip, prompt):
    import minicpmo.utils as media
    import torch

    # The reference video sampler takes its budget from a module-level setting.
    previous = media.MAX_NUM_FRAMES
    try:
        media.MAX_NUM_FRAMES = 128
        frames, audio, _ = media.get_video_frame_audio_segments(
            str(clip),
            stack_frames=1,
            use_ffmpeg=True,
            adjust_audio_length=False,
        )
    finally:
        media.MAX_NUM_FRAMES = previous
    if not frames:
        raise ValueError("No frames decoded")
    content = []
    for i, frame in enumerate(frames):
        content.append(frame)
        if audio and i < len(audio):
            content.append(audio[i])
    with torch.inference_mode():
        text = model.model.chat(
            msgs=[{"role": "user", "content": content + [prompt]}],
            max_new_tokens=512,
            max_inp_length=25600,
            do_sample=False,
            use_image_id=False,
            max_slice_nums=1,
            use_tts_template=False,
            enable_thinking=False,
            generate_audio=False,
            omni_mode=bool(audio),
        )
    if isinstance(text, tuple):
        text = text[0]
    if not isinstance(text, str):
        raise TypeError("Expected text from Probe inference")
    return text.strip()


def predict(sample: dict, model, scratch: Path, options: dict, window: str) -> dict:
    templates = _prompts(options["prompts"], sample["prompt_sha256"])
    states = sample.get("states") if sample["task"] == "realtime_state_monitor" else None
    choices = [sample["ground_truth"][i]["response"] for i in sample["order"] or []]
    predictions = []
    for probe in sample["probes"]:
        # A clip ending at the probe, never the full source or a centered cut.
        end = int(probe["time_sec"])
        clip = scratch / f"prefix-{end}.mp4"
        if not clip.exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-ss",
                    "0",
                    "-i",
                    sample["video"],
                    "-t",
                    str(end),
                    "-c:v",
                    "libx264",
                    "-c:a",
                    "aac",
                    "-movflags",
                    "+faststart",
                    str(clip),
                ],
                check=True,
            )
        prompt = templates.build_probe_prompt(
            sample["task"],
            sample["question"],
            probe["time_sec"],
            occurred_count=probe["gt_idx"],
            event=sample.get("event"),
            target=sample.get("target"),
            states=states,
            options=choices or None,
        )
        raw = _generate(model, clip, prompt)
        parsed = templates.parse_response(sample["task"], raw, states=states)
        predictions.append({**probe, "raw_response": raw, "parsed": parsed})
    return {
        "task": sample["task"],
        "ground_truth": sample["ground_truth"],
        "order": sample["order"],
        "predictions": predictions,
    }


def _correct(row, p):
    task, i = row["task"], p["gt_idx"]
    event, answer = row["ground_truth"][i], p["parsed"]
    post = p["probe_type"] == "post"
    if task in CHOICE_TASKS:
        return answer.get("choice") == chr(65 + row["order"].index(i))
    if task in COUNT_TASKS:
        return answer.get("count") is not None and int(answer["count"]) == i + int(post)
    if task == "realtime_state_monitor":
        return (answer.get("state") or "").lower() == event[
            "state_to" if post else "state_from"
        ].lower()
    if bool(answer.get("triggered")) != post:
        return False
    if post and task == "explicit_target_grounding":
        return (
            bool(event["position"])
            and (answer.get("position") or "").lower() == event["position"].lower()
        )
    if post and task == "snapshot_counting":
        return answer.get("count") is not None and int(answer["count"]) == int(event["count"])
    return True


def score(rows: list[dict], options: dict, window: str) -> dict:
    values = defaultdict(list)
    for row in rows:
        task = row["task"]
        expected = {"post"} if task in CHOICE_TASKS else {"pre", "post"}
        checks = [{} for _ in row["ground_truth"]]
        for p in row["predictions"]:
            idx, kind = p["gt_idx"], p["probe_type"]
            if not 0 <= idx < len(checks) or kind in checks[idx]:
                raise ValueError("Unknown or duplicate probe")
            checks[idx][kind] = _correct(row, p)
        for group in checks:
            if group.keys() != expected:
                raise ValueError("Incomplete probe pair")
            values[task].append(all(group.values()))
    subtasks = {task: 100 * fmean(v) for task, v in values.items()}
    return {
        "score": fmean(subtasks.values()),
        "subtasks": subtasks,
        "events": {task: len(v) for task, v in values.items()},
        "metric": "paired_accuracy",
    }
