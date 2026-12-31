"""LVOmniBench with the benchmark's letter parser and task taxonomy."""

import json
import re

from .mcq import prediction, sample, score

__all__ = ["predict", "samples", "score"]

_GROUPS = {
    "Human-Centric Understanding": "Understanding",
    "Event Understanding": "Understanding",
    "Music Perception": "Perception",
    "Attribute Perception": "Perception",
    "Counting": "Perception",
    "Spatial Inference": "Inference",
    "Temporal Inference": "Inference",
    "Sound Inference": "Inference",
    "Logical Reasoning": "Logical Reasoning",
}


def samples(root, options, window):
    source = root / options.get("annotation", "data.json")
    for row in json.loads(source.read_text(encoding="utf-8")):
        lines = "\n".join(row["options"])
        prompt = (
            f"Question: {row['question']}\nOptions:\n{lines}\n\n"
            "Select the best answer from the options above. Directly provide the letter "
            "representing your choice and nothing else. Do not include the full text of the "
            "option, do not provide any explanation."
        )
        task = row["question_type"]
        groups = {
            "difficulty": row["difficulty"],
            "group": _GROUPS[task],
            "task": task,
            "audio": row["audio_type"],
            "category": row["video_category"],
        }
        yield sample(
            row["question_id"],
            root / "videos" / f"{row['video_id']}.mp4",
            prompt,
            row["correct_option"],
            groups,
        )


def _extract(raw):
    """Preserve LVOmniBench's A–F fallback even for questions with four choices."""
    text = raw.upper().strip()
    for pattern in (r"^([A-F])(?=$|[.): ,])", r"ANSWER\s*(?:IS|:)\s*([A-F])"):
        match = re.search(pattern, text)
        if match:
            return match[1]
    isolated = re.findall(r"\b[A-F]\b", text)
    if isolated:
        return min(isolated)
    return next((c for c in text if c in "ABCDEF"), None)


def predict(sample, model, scratch, options, window):
    raw = model.generate(
        sample["video"],
        sample["prompt"],
        use_audio=True,
        sample_fps=1.0,
        max_frames=128,
        audio_sampling="duration_adaptive_pm1",
        audio_chunk_length=1.0,
        max_new_tokens=32,
        max_input_tokens=40960,
        num_beams=3,
        use_tts_template=False,
    )
    return prediction(sample, raw, _extract(raw))
