"""Multiple-choice records, metrics and sidecar audio for Daily-Omni and WorldSense."""

import re
from collections import Counter, defaultdict
from pathlib import Path


def sample(qid, video, prompt, answer, groups, **metadata):
    answer = str(answer).strip().upper()
    if not re.fullmatch("[A-F]", answer):
        raise ValueError(f"Expected a choice letter for question {qid}, got {answer!r}")
    return {
        "id": str(qid),
        "video": str(video),
        "prompt": prompt,
        "answer": answer,
        "groups": groups,
        **metadata,
    }


def prediction(item, raw, letter):
    return {
        "raw": raw,
        "prediction": letter,
        "answer": item["answer"],
        "groups": item["groups"],
    }


def score(rows, options, window):
    """Report question-weighted accuracy. A question can belong to several breakdowns."""
    if not rows:
        raise ValueError("Cannot score an empty set")
    total, hits = defaultdict(Counter), defaultdict(Counter)
    correct = 0
    for row in rows:
        ok = row["prediction"] is not None and row["prediction"] == row["answer"]
        correct += ok
        for axis, key in row["groups"].items():
            total[axis][key] += 1
            hits[axis][key] += ok
    details = {
        axis: {
            key: {"correct": hits[axis][key], "total": n, "score": 100 * hits[axis][key] / n}
            for key, n in counts.items()
        }
        for axis, counts in total.items()
    }
    return {
        "score": 100 * correct / len(rows),
        "correct": correct,
        "total": len(rows),
        "unparsed": sum(row["prediction"] is None for row in rows),
        "alignment_failures": sum(row.get("failure") == "audio_alignment" for row in rows),
        "subtasks": {
            f"{axis}/{key}": stats["score"]
            for axis, stats_by_key in details.items()
            for key, stats in stats_by_key.items()
        },
        "breakdown": details,
    }


def sidecar_sample(qid, video, audio, question, choices, answer, groups):
    """Daily-Omni and WorldSense supply labelled options and a separate WAV."""
    if not isinstance(choices, list) or len(choices) not in (3, 4):
        raise ValueError(f"Expected three or four choices for question {qid}")
    options = [re.sub(rf"^{label}\.\s*", "", text) for label, text in zip("ABCD", choices)]
    lines = "\n".join(f"{label}. {text}" for label, text in zip("ABCD", options))
    # The punctuation here is intentional. Keep the evaluated template unchanged.
    prompt = (
        "Carefully read the following question and select the letter corresponding to the correct "
        "answer.Highlight the applicable choices without giving explanations.\n"
        f"{question}\nOptions:\n{lines.rstrip()}\n"
        "Please select the correct answer from the options above. Only respond with the letter."
    )
    return sample(qid, video, prompt, answer, groups, audio=str(audio), choices=options)


def choice_from_text(raw, choices):
    """Rule-only extraction with explicit selections before option-text matches."""
    text = " ".join(raw.upper().split())
    selection = re.search(
        r"\b(?:ANSWER|OPTION|CHOICE|CHOOSE|SELECT)(?:\s+IS)?\s*[:：]?\s*[(\[]?([A-D])\b",
        text,
    )
    if selection:
        return selection[1]
    if len(text) <= 3:
        return next((c for c in "ABCD" if c in text), None)
    match = re.search(r"(?:^|[(\[（])([A-D])(?=$|[.,;:)\]） ])", text)
    if match:
        return match[1]
    for label, choice in zip("ABCD", choices):
        value = choice.upper()
        if value and (text == value or (len(value) > max(3, len(text) / 2) and value in text)):
            return label
    return None


def _times(duration, cap):
    if duration <= cap:
        return [float(i) for i in range(max(1, int(duration)))]
    # Midpoint of each equal-sized bin on a 100 ms grid, not linspace endpoints.
    gap = int(duration / 0.1) / cap
    return [round(int(i * gap + gap / 2) * 0.1, 1) for i in range(cap)]


def _sidecar_media(item, cap):
    import decord
    import librosa
    from PIL import Image

    from ..media import PreparedMedia

    video, audio = Path(item["video"]), Path(item["audio"])
    reader = decord.VideoReader(str(video), ctx=decord.cpu(0), num_threads=1)
    fps = float(reader.get_avg_fps())
    duration = len(reader) / fps
    times = _times(duration, cap)
    wav, rate = librosa.load(str(audio), sr=16000, mono=True)
    starts = [int(t * rate) for t in times]
    stops = starts[1:] + [int(len(wav) / rate * rate)]
    segments = [wav[a:b] for a, b in zip(starts, stops) if a < len(wav) and b > a]
    if not segments:
        raise ValueError(f"No usable audio for {item['id']}")
    # A shorter audio track can end before the last frame. Keep only complete pairs.
    times = times[: len(segments)]
    indices = [min(len(reader) - 1, int(t * fps)) for t in times]
    frames = [Image.fromarray(rgb).convert("RGB") for rgb in reader.get_batch(indices).asnumpy()]
    return PreparedMedia(video, audio, times, frames, segments, duration)


def predict_sidecar(item, model, *, cap, beams, count_alignment_errors=False):
    media = _sidecar_media(item, cap)
    try:
        raw = model.generate_media(
            media,
            item["prompt"],
            max_new_tokens=128,
            max_input_tokens=32768,
            num_beams=beams,
            use_tts_template=True,
            merge_audio_from_same_content=True,
        )
    except RuntimeError as exc:
        # WorldSense can produce a one-token mismatch between the merged audio
        # embeddings and the placeholder span. Keep these questions in the denominator.
        sizes = re.search(
            r"Target sizes: \[(\d+), (\d+)\]\.\s+Tensor sizes: \[(\d+), \2\]", str(exc)
        )
        if (
            not count_alignment_errors
            or "expanded size of the tensor" not in str(exc)
            or not sizes
            or int(sizes[1]) != int(sizes[3]) + 1
        ):
            raise
        return {**prediction(item, "", None), "failure": "audio_alignment"}
    text = raw.replace("<|tts_eos|>", "").strip()
    return prediction(item, raw, choice_from_text(text, item["choices"]))
