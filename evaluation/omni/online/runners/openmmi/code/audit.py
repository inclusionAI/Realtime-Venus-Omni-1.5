"""Score OmniMMI-PA from the current Realtime-Venus-Omni-1.5 traces and the benchmark labels."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile


STEP_MS = 500
MAX_FRAMES = 16


def read(path):
    return json.loads(path.read_bytes())


def events(trace):
    output = []
    parts = []
    onset = None
    for step in [*trace, {"action": "listen"}]:
        if step["action"] == "speak":
            if onset is None:
                onset = step["t"]
            parts.append(step["text"])
            if not step["end"]:
                continue
        text = "".join(parts).strip()
        if text:
            output.append({"start": onset, "text": text})
        parts.clear()
        onset = None
    return output


def pa_summary(rows):
    n = len(rows)
    if not n:
        return {"samples": 0, "complete": False}
    tp = fp = dup = first = 0
    for row in rows:
        start, end = row["answer"]
        times = row["response_times_seconds"]
        hits = sum(start <= time <= end for time in times)
        tp += int(hits > 0)
        fp += len(times) - int(hits > 0)
        dup += max(0, hits - 1)
        first += int(bool(times) and start <= times[0] <= end)
    fn = n - tp
    return {
        "samples": n, "complete": n == 200, "official_first_trigger_accuracy": first / n,
        "one_to_one_micro_f1": 2 * tp / (2 * tp + fp + fn), "precision": tp / max(1, tp + fp),
        "recall": tp / n, "tp": tp, "fp": fp, "fn": fn, "duplicate_in_window": dup,
    }


def score_case(label, trace_dir, config, index):
    sample_id = f"pa-{index:04d}"
    result = read(trace_dir / f"{sample_id}.json")
    fields = ("model", "index_sha256", "system", "step_ms", "first_chunk_ms", "max_frames", "visual_only")
    if (result["sample_id"] != sample_id or result["arm"] != "pa_v"
            or any(result[key] != config[key] for key in fields)
            or any(result[key] != label[key] for key in ("video", "question", "answer"))):
        raise ValueError(f"Prediction does not match the input and run configuration for {sample_id}")

    steps = result["trace"]
    duration_ms = result["info"]["duration_ms"]
    if len(steps) != math.ceil(duration_ms / STEP_MS) or any(
        step["t"] != min((index + 1) * STEP_MS, duration_ms) / 1000
        or step["frames"] != min(index + 1, MAX_FRAMES)
        for index, step in enumerate(steps)
    ):
        raise ValueError(f"Invalid replay clock or frame window for {sample_id}")

    predictions = events(steps)
    times = [event["start"] for event in predictions]
    if predictions != result["events"] or times != result["response_times_seconds"]:
        raise ValueError(f"Stored events differ from the trace for {sample_id}")
    start, end = label["answer"]
    hits = sum(start <= time <= end for time in times)
    first = "silent" if not times else "early" if times[0] < start else "late" if times[0] > end else "hit"
    return {
        "sample_id": sample_id, "video": label["video"], "answer": label["answer"],
        "first": first, "events": predictions, "tp": int(hits > 0),
        "fp": len(times) - int(hits > 0), "duplicates": max(0, hits - 1),
    }


def score(run_dir, labels_path, model, *, smoke=False):
    labels = read(labels_path)
    if len(labels) != 200 or len({row["video"] for row in labels}) != len(labels):
        raise ValueError("Expected 200 unique examples in the OmniMMI-PA labels")
    if smoke:
        labels = labels[:1]
    run = run_dir / "ms500"
    config = read(run / "config.json")
    from venus_merged import checkpoint_directory

    if (Path(config["model"]).resolve() != checkpoint_directory(model)
            or (config["fps"], config["step_ms"], config["first_chunk_ms"],
                config["max_frames"], config["visual_only"], config["kv"], config["max_speak"])
            != (2, STEP_MS, 535, MAX_FRAMES, True, [8000, 6000], 128)):
        raise ValueError("Expected the configured Realtime-Venus-Omni-1.5 model and its 500 ms visual profile")
    traces = run / "pa_v"
    expected = {f"pa-{index:04d}.json" for index in range(len(labels))}
    if {path.name for path in traces.glob("pa-*.json")} != expected:
        raise ValueError(f"Expected exactly {len(labels)} OmniMMI-PA traces in {traces}")
    samples = [score_case(row, traces, config, index) for index, row in enumerate(labels)]
    first = Counter(row["first"] for row in samples)
    metrics = pa_summary([
        {"answer": row["answer"], "response_times_seconds": [event["start"] for event in row["events"]]}
        for row in samples
    ])
    return {"config": config, "scores": metrics, "first": dict(first), "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    run = args.run_dir / "pilot" if args.smoke else args.run_dir
    report = score(run, args.labels, args.model, smoke=args.smoke)
    report["scope"] = "smoke" if args.smoke else "full"
    output = run / ("SMOKE_SCORE.json" if args.smoke else "audit.json")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    Path(file.name).replace(output)
    print(json.dumps(report["scores"], indent=2))


if __name__ == "__main__":
    main()
