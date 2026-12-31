"""Build the 1,000-question Memory cohort from the original public OmniVideoBench dataset."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

from memory_media import safe_media


ANNOTATIONS_SHA256 = "2a455848b45ea170ae0f071bf792d3cf68a284575d767fdf3566585fc9878b8b"
OPTION = re.compile(r"^([A-D])[.)]\s*")
TIMECODE = re.compile(r"(?<![\d:])(?:[0-9]{1,2}:){1,2}[0-5]\d(?:\.\d+)?(?![\d:])")
PROMPT = "Answer the multiple-choice question based on the video and its audio. Output only the correct option letter."


def seconds(text):
    value = 0.
    for field in text.split(":"):
        value = value * 60 + float(field)
    return value


def evidence_times(row, modality):
    return [list(map(seconds, TIMECODE.findall(step.get("evidence") or "")))
            for step in row["reasoning_steps"] if step.get("modality") == modality]


def question_prompt(row):
    if len(row["options"]) != 4:
        raise ValueError("Each OmniVideoBench question requires four options")
    options = []
    for letter, text in zip("ABCD", row["options"]):
        text = text.strip()
        if label := OPTION.match(text):
            if label[1] != letter:
                raise ValueError("OmniVideoBench option labels are out of order")
            text = text[label.end():]
        options.append(f"{letter}. {text}")
    prompt = "\n".join((PROMPT, row["question"].strip(), *options))
    if any(marker in prompt for marker in ("<|", "<image>", "</image>")):
        raise ValueError("Reserved controls found in the question")
    return prompt


def probe(entry):
    import av

    path, questions = entry
    with av.open(path, timeout=(8, 18)) as media:
        if not media.streams.video or not media.streams.audio or media.duration is None:
            raise ValueError(f"Both media streams and a duration are required: {path}")
        duration = media.duration / av.time_base
        origin = (media.start_time or 0) / av.time_base
        stream = media.streams.audio[0]
        offset = (float(stream.start_time * stream.time_base) - origin
                  if stream.start_time is not None else 0.)
    if any(abs(duration - row["declared"]) > 1 for row in questions) or not -1e-6 <= offset <= .15:
        raise ValueError(f"Unexpected media timing: {path}")
    return Path(path).stem, dict(path=path, seconds=duration, audio_offset=max(0., offset), qa=questions)


def prepare(dataset, output):
    payload = (dataset / "data.json").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != ANNOTATIONS_SHA256:
        raise ValueError("Expected data.json from the original flat OmniVideoBench release")
    entries = defaultdict(list)
    subsets = dict(early_audio=[], early_visual=[])
    for index, row in enumerate(json.loads(payload)):
        duration = seconds(row["duration"])
        path = dataset / row["video"]
        if path.parent.resolve() != (dataset / "videos").resolve():
            raise ValueError(f"Expected video under the dataset media directory: {path}")
        path = safe_media(path)
        if row["correct_option"] not in "ABCD" or len(row["correct_option"]) != 1:
            raise ValueError(f"Invalid answer key for sample {index}")
        audio = evidence_times(row, "audio")
        group = "other"
        for key, evidence in (("early_audio", audio), ("early_visual", evidence_times(row, "vision"))):
            if evidence and all(evidence) and max(map(max, evidence)) <= duration - 19:
                subsets[key].append(index)
        if index in subsets["early_audio"]:
            group = "audio_outside16"
        elif audio and all(audio) and duration - 16 <= min(map(min, audio)) <= max(map(max, audio)) <= duration:
            group = "audio_inside16"
        entries[str(path)].append(dict(id=index, prompt=question_prompt(row), gold=row["correct_option"],
                                      audio_type=row["audio_type"], task=row["question_type"],
                                      subset=group, declared=duration))
    if (len(entries), sum(map(len, entries.values())), *map(len, subsets.values())) != (628, 1000, 655, 527):
        raise ValueError("Unexpected OmniVideoBench cohort or subset size")
    with ThreadPoolExecutor(max_workers=12) as pool:
        videos = dict(pool.map(probe, entries.items()))
    assignments = [[] for _ in range(16)]
    loads = [0.] * len(assignments)
    for key in sorted(videos, key=lambda name: videos[name]["seconds"], reverse=True):
        lane = min(range(len(assignments)), key=loads.__getitem__)
        assignments[lane].append(key)
        loads[lane] += videos[key]["seconds"]
    cohort = dict(annotations_sha256=digest, entries=videos, assignments=assignments,
                  smoke=["video_17"], score_subsets=subsets)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(cohort, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Prepared {len(videos)} videos and 1000 questions at {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        prepare(args.dataset.resolve(), args.output.resolve())
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
