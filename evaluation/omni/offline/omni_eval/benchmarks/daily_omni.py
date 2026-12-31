"""Daily-Omni from the released question file and extracted video folders."""

import json

from .mcq import predict_sidecar, score, sidecar_sample

__all__ = ["predict", "samples", "score"]


def samples(root, options, window):
    source = root / options.get("annotation", "qa.json")
    for index, row in enumerate(json.loads(source.read_text(encoding="utf-8"))):
        vid = row["video_id"]
        folder = root / "Videos" / vid
        yield sidecar_sample(
            index,
            folder / f"{vid}_video.mp4",
            folder / f"{vid}_audio.wav",
            row["Question"],
            row["Choice"],
            row["Answer"],
            {
                "type": row["Type"],
                "duration": str(float(str(row["video_duration"]).removesuffix("s"))),
                "category": row["video_category"],
            },
        )


def predict(sample, model, scratch, options, window):
    return predict_sidecar(sample, model, cap=128, beams=3)
