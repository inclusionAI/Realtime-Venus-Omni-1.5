"""StreamingBench offline runner with per-question scoring and causal polling."""

import json
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from . import windows

# These published timestamps otherwise seek outside the playable source.
# Match both the filename and original value so corrected releases are unchanged.
_TIME_FIXES = {
    ("sample_132_real.mp4", "00:12450"): "00:12:50",
    ("sample_32_Anomaly_Context_Understanding.mp4", "00:21:00"): "00:00:21",
    ("sample_32_Anomaly_Context_Understanding.mp4", "05:11:00"): "00:05:11",
    ("sample_41_Scene_Understanding_26-50.mp4", "00:06:22"): "00:05:16",
    ("sample_23_Source_Discrimination.mp4", "00:04:04"): "00:03:45",
}
_CONTEXT = {
    "Anomaly Context Understanding",
    "Misleading Context Understanding",
    "Sequential Question Answering",
    "Proactive Output",
}
_LETTER_INSTRUCTION = (
    "\n\nCRITICAL OUTPUT FORMAT:\n"
    "Your response must be exactly one uppercase letter: A, B, C, or D.\n"
    "The letter must be the first character. Do not explain your answer.\n\nAnswer:"
)
_LETTER = r"\s*[\[(]?([A-D])\b"
_PATTERNS = [
    r"(?i:\b(?:answer|option|choice)\s*(?:is|would\s+be|:)?)" + _LETTER,
    r"\b([A-D])(?i:\s+(?:is|would\s+be)\s+(?:the\s+)?(?:correct|best)\s+(?:answer|option|choice)\b)",
    r"(?i:\b(?:therefore|thus|hence|so)[,:]?)" + _LETTER,
    r"\b([A-D])\s*[).]?\s*$",
]


def _choice(text: str) -> str:
    """Keep the first letter, otherwise use the last explicit choice."""
    text = text.strip()
    if not text:
        return ""
    if text[0] in "ABCD" or (len(text) == 1 and text in "abcd"):
        return text[0].upper()
    matches = ((m.start(), m.group(1)) for pattern in _PATTERNS for m in re.finditer(pattern, text))
    return max(matches, default=(-1, ""))[1]


def _seconds(stamp: str) -> int:
    total = 0
    for part in stamp.split(":"):
        total = total * 60 + int(part)
    return total


def _choice_prompt(template: str, q: dict, context: str, sequential: bool) -> tuple[str, str]:
    # The benchmark template has exactly four slots, including for annotations
    # with extra distractors. Earlier SQA turns use the released answers.
    options = q["options"][:4]
    if len(options) != 4:
        raise ValueError("Expected at least four StreamingBench choices")
    if not options[0].startswith("A."):
        options = [f"{k}. {v}" for k, v in zip("ABCD", options)]
    if not sequential:
        return template.format(q["question"], *options) + "\n\nThe best option is:", ""

    prompt = template.format(context, q["question"], *options)
    if not context:
        context = (
            "Here are the contextual information related to the video. "
            "Please answer the questions based on the contextual information: "
        )
    context += (
        f"At timestamp {q['time_stamp']}, the following question and answer occurred: "
        f"Question: {q['question']}; Options: {', '.join(options)}; Answer: {q['answer']}; "
    )
    return prompt, context


def samples(root: Path, options: dict, window: str):
    src = root / "src"
    data = src / "data"
    base = windows.template(src / "benchmark" / "StreamingBench.py", "PROMPT_TEMPLATE")
    templates = {
        "real": base,
        "omni": base,
        "sqa": windows.template(src / "benchmark" / "StreamingBenchSQA.py", "PROMPT_TEMPLATE"),
        "proactive": windows.template(
            src / "benchmark" / "StreamingBenchProactive.py", "PROMPT_TEMPLATE_PROACTIVE"
        ),
    }
    for split, template in templates.items():
        raw = json.loads((data / f"questions_{split}.json").read_text(encoding="utf-8"))
        for i, group in enumerate(raw):
            context = ""
            for j, segment in enumerate(group if split == "sqa" else [group]):
                # Rebase preprocessed annotations even if generated on another machine.
                video = Path(segment["video_path"]).name
                for k, q in enumerate(segment["questions"]):
                    stamp = q["time_stamp"]
                    task = q["task_type"]
                    item = {
                        "id": f"{split}-{i}-{j}-{k}",
                        "video": str(data / "videos" / video),
                        "task": task,
                        "group": "contextual" if task in _CONTEXT else split,
                        "time": _seconds(_TIME_FIXES.get((video, stamp), stamp)),
                    }
                    if split == "proactive":
                        query = (
                            f"{q['question']} Is it the right time to output "
                            f'"{q["ground_truth_output"]}"? You can only answer yes or no.'
                        )
                        item.update(
                            gate=template.format(query),
                            prompt=template.format(q["question"]),
                            target_time=_seconds(q["ground_truth_time_stamp"]),
                            target=q["ground_truth_output"],
                        )
                    else:
                        prompt, context = _choice_prompt(template, q, context, split == "sqa")
                        item.update(
                            prompt=prompt.rstrip() + _LETTER_INSTRUCTION, target=q["answer"]
                        )
                    yield item


def _media(model, source: Path, scratch: Path, interval: tuple):
    from minicpmo.utils import get_audio_segments

    start, end = interval
    clip = windows.cut(source, scratch / f"clip-{start}-{end}.mp4", start, end)
    images = model.get_media(
        clip,
        use_audio=False,
        sample_fps=1.0,
        max_frames=128,
        timestamp_sampling="official_minicpmo",
    )
    # The reference pads or crops the *whole* track to one second per frame.
    audio = get_audio_segments(
        images.timestamps,
        images.duration_seconds,
        str(clip),
        sr=16000,
        adjust_length=True,
        use_ffmpeg=False,
    )
    if audio is not None and len(audio) != len(images.frames):
        raise RuntimeError(f"Misaligned audio for {source.name}")
    return replace(images, audio_segments=audio)


def _ask(model, media, prompt: str) -> str:
    return model.generate_media(
        media,
        prompt,
        num_beams=3,
        max_new_tokens=32,
        max_input_tokens=40960,
        use_tts_template=False,
        merge_audio_from_same_content=True,
    ).strip()


def _correct(row: dict) -> bool:
    if "target_time" in row:
        return (
            row["trigger"] is not None
            and all(poll["response"] for poll in row["polls"])
            and abs(row["trigger"] - row["target_time"]) <= 2
            and row["target"] in row["response"]
        )
    return _choice(row["response"]) == row["target"]


def predict(sample: dict, model, scratch: Path, options: dict, window: str) -> dict:
    source = Path(sample["video"])
    t = sample["time"]
    result = {key: sample[key] for key in ("task", "group", "target")}
    if "gate" in sample:
        # The first affirmative gate ends polling. Ask again on exactly that clip.
        result.update(target_time=sample["target_time"], polls=[], trigger=None, response="")
        for end in range(t + 1, sample["target_time"] + 5):
            span = windows.interval(t, end, window)
            media = _media(model, source, scratch, span)
            answer = _ask(model, media, sample["gate"])
            result["polls"].append({"interval": list(span), "response": answer})
            if "yes" in answer.lower():
                result.update(trigger=end, response=_ask(model, media, sample["prompt"]))
                break
            del media
        if not result["polls"]:
            raise ValueError(f"Invalid polling interval for {sample['id']}")
    else:
        span = windows.interval(max(0, t - 60), t, window)
        media = _media(model, source, scratch, span)
        answer = _ask(model, media, sample["prompt"])
        result.update(interval=list(span), response=answer, choice=_choice(answer))
    result["correct"] = _correct(result)
    return result


def score(rows: list[dict], options: dict, window: str) -> dict:
    tasks, groups = defaultdict(list), defaultdict(list)
    for row in rows:
        valid = _correct(row)
        tasks[row["task"]].append(valid)
        groups[row["group"]].append(valid)
    hits = sum(map(sum, tasks.values()))
    return {
        "score": 100 * hits / len(rows),
        "correct": hits,
        "total": len(rows),
        "groups": {name: 100 * sum(v) / len(v) for name, v in groups.items()},
        "subtasks": {name: 100 * sum(v) / len(v) for name, v in tasks.items()},
        "counts": {name: {"correct": sum(v), "total": len(v)} for name, v in tasks.items()},
    }
