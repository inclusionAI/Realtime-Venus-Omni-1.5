"""WorldSense test split with the paired audio track, without subtitles."""

import ast
import csv

from .mcq import predict_sidecar, score, sidecar_sample

__all__ = ["predict", "samples", "score"]


def _records(source):
    if source.suffix == ".tsv":
        with source.open(encoding="utf-8-sig", newline="") as handle:
            yield from csv.DictReader(handle, delimiter="\t")
    elif source.suffix == ".parquet":
        import pyarrow.parquet as pq

        yield from pq.read_table(source).to_pylist()
    else:
        raise ValueError(f"Expected a TSV or Parquet file, got {source}")


def samples(root, options, window):
    if "annotation" in options:
        files = [root / options["annotation"]]
    elif (root / "WorldSense.tsv").is_file():
        files = [root / "WorldSense.tsv"]
    else:
        files = sorted((root / "data").glob("test-*.parquet"))
    if not files:
        raise FileNotFoundError("WorldSense needs WorldSense.tsv or data/test-*.parquet")
    for path in files:
        for row in _records(path):
            choices = row["candidates"]
            if isinstance(choices, str):
                choices = ast.literal_eval(choices)
            vid = row["video"]
            yield sidecar_sample(
                row["index"],
                root / "videos" / f"{vid}.mp4",
                root / "audios" / f"{vid}.wav",
                row["question"],
                choices,
                row["answer"],
                {
                    "domain": row["domain"],
                    "task": row["task_type"],
                    "task_domain": row["task_domain"],
                    "duration": row["duration"],
                },
            )


def predict(sample, model, scratch, options, window):
    return predict_sidecar(sample, model, cap=64, beams=1, count_alignment_errors=True)
