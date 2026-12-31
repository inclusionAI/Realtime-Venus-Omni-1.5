"""Score each question using the maximum of its four option logits."""

import argparse
import json
import math
from pathlib import Path

OPTIONS = "ABCD"


def read(path):
    return json.loads(path.read_bytes())


def summarize(cohort, predictions):
    entries = cohort["entries"]
    files = {path.stem: path for path in predictions.glob("video_*.json")}
    if files.keys() != entries.keys():
        raise ValueError(f"Expected {len(entries)} videos, found {len(files)}. "
                         f"Missing {len(entries.keys() - files.keys())}, unexpected {len(files.keys() - entries.keys())}.")
    verdicts = {}
    for key, entry in entries.items():
        result = read(files[key])
        if (result["video"], result["duration"]) != (key, entry["seconds"]):
            raise ValueError(f"Video differs from its evaluation input: {key}")
        expected = {row["id"]: row["gold"] for row in entry["qa"]}
        rows = result["predictions"]
        if len(rows) != len(expected) or {row["id"] for row in rows} != expected.keys():
            raise ValueError(f"Question IDs differ for video {key}")
        for row in rows:
            question_id = row["id"]
            logits = row["logits"]
            if (question_id in verdicts or row["gold"] != expected[question_id]
                    or len(logits) != len(OPTIONS) or not all(math.isfinite(value) for value in logits)):
                raise ValueError(f"Invalid option logits or answer key for question {question_id}")
            answer = OPTIONS[max(range(len(logits)), key=logits.__getitem__)]
            if answer != row["restricted"]:
                raise ValueError(f"Saved prediction differs from the option logits for question {question_id}")
            verdicts[question_id] = answer == row["gold"]

    subsets = cohort["score_subsets"]
    reserved = subsets.keys() & {"overall", "metric"}
    if reserved:
        raise ValueError(f"Reserved score subset names: {', '.join(sorted(reserved))}")
    metrics = {}
    for name, ids in {"overall": verdicts.keys(), **subsets}.items():
        if not ids or len(ids) != len(set(ids)) or not verdicts.keys() >= set(ids):
            raise ValueError(f"Score subset {name!r} must contain unique, known question IDs")
        correct = sum(verdicts[question_id] for question_id in ids)
        metrics[name] = {"correct": correct, "total": len(ids),
                         "accuracy_percent": round(100 * correct / len(ids), 2)}
    return {"metric": "restricted_option_logits", **metrics}


def smoke_summary(cohort, predictions):
    video, = cohort["smoke"]
    root = predictions.parent
    sample = root / "smoke" / (video + ".json")
    receipt = read(root / "SMOKE_VERIFIED.json")
    if receipt["video"] != video or read(sample) != read(predictions / sample.name):
        raise ValueError("Smoke logits differ from the verified OmniVideoBench run")
    selected = {"entries": {video: cohort["entries"][video]}, "score_subsets": {}}
    summary = summarize(selected, sample.parent)
    return dict(scope="smoke", video=video, items=summary["overall"]["total"], **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--cohort", type=Path, default=Path("__VENUS_MEMORY_OVB_COHORT__"))
    parser.add_argument("--smoke", action="store_true", help="Score only the verified smoke video")
    args = parser.parse_args()
    cohort = read(args.cohort)
    if args.smoke:
        from venus_merged import merged_manifest
        root = args.predictions.parent
        cfg = read(Path(__file__).resolve().parents[1] / "RUN_CONFIG.json")
        if read(root / "CHECKPOINT.json") != merged_manifest(cfg["checkpoint"]):
            raise ValueError("The smoke logits belong to another checkpoint")
        summary = smoke_summary(cohort, args.predictions)
        path = root / "SMOKE_SCORE.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(summary, indent=2) + "\n")
        temporary.replace(path)
        print(path, json.dumps(summary))
    else:
        print(json.dumps(summarize(cohort, args.predictions), indent=2))


if __name__ == "__main__":
    main()
