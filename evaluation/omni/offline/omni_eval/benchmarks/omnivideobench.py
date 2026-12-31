"""OmniVideoBench video QA, accepting either flat or video-grouped annotations."""

import json
import re
from pathlib import Path

from .mcq import prediction, sample, score

__all__ = ["predict", "samples", "score"]


def _duration(value):
    seconds = 0
    for field in value.split(":"):
        seconds = seconds * 60 + int(field)
    for end, label in ((60, "0-1"), (300, "1-5"), (600, "5-10"), (1800, "10-30")):
        if seconds <= end:
            return label
    return ">30"


def samples(root, options, window):
    source = root / options.get("annotation", "data.json")
    index = 0
    for video in json.loads(source.read_text(encoding="utf-8")):
        name = Path(video["video"]).stem
        for qa in video.get("questions", [video]):
            lines = "\n".join(qa["options"])
            prompt = (
                "You are given a video. Based on the content of the video, answer the "
                "following question:\n\n"
                f"Question:\n{qa['question']}\n\nOptions:\n{lines}\n\n"
                "Answer with the option's letter directly (e.g., A, B, C, or D). "
                "If your access to the video content is limited, at least one option "
                "that is more likely than the others must be chosen. "
                "Do not give any other reason for not choosing!"
            )
            groups = {
                "audio": qa["audio_type"].lower(),
                "duration": _duration(video["duration"]),
                "task": qa["question_type"],
            }
            yield sample(
                index, root / "videos" / f"{name}.mp4", prompt, qa["correct_option"], groups
            )
            index += 1


def _extract(raw):
    """A leading labelled choice or an explicit selection, never a letter inside prose."""
    text = re.sub(r"(?im)^\s*</?(think|box)>\s*$", "", raw).strip().upper()
    text = re.sub(r"^ASSISTANT\s*[:：]\s*", "", text)
    match = re.match(r"([A-D])(?:$|\s*[.)])", text)
    if not match:
        match = re.match(
            r"(?:(?:THE\s+)?(?:ANSWER|BEST\s+OPTION)\s*(?:IS|:)\s*|OPTION\s*|"
            r"I\s+(?:CHOOSE|SELECT)\s+(?:OPTION\s+)?)([A-D])(?=$|[.)\s])",
            text,
        )
    return match[1] if match else None


def predict(sample, model, scratch, options, window):
    raw = model.generate(
        sample["video"],
        sample["prompt"],
        use_audio=True,
        sample_fps=1.0,
        max_frames=128,
        audio_sampling="official_partition",
        audio_chunk_length=-1.0,
        max_new_tokens=32,
        max_input_tokens=40960,
        num_beams=3,
        use_tts_template=False,
    )
    return prediction(sample, raw, _extract(raw))
