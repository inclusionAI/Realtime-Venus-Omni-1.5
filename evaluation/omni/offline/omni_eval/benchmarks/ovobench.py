"""OVO-Bench, offline protocol on each independently released prefix."""

import json
import re
from collections import defaultdict
from pathlib import Path

from . import windows

GROUPS = {
    "backward": ("EPM", "ASI", "HLD"),
    "realtime": ("STU", "OJR", "ATR", "ACR", "OCR", "FPD"),
    "forward": ("REC", "SSR", "CRR"),
}


def _prompts(root: Path) -> dict:
    # Keep leading and trailing newlines, trimming only end-of-line spaces.
    result = {}
    for key in ("BR", *GROUPS["forward"]):
        text = windows.template(root / "constant.py", key + "_PROMPT_TEMPLATE")
        result[key] = "\n".join(line.rstrip() for line in text.split("\n"))
    return result


def _probes(row: dict, prompts: dict, clips: Path) -> list[dict]:
    task = row["task"]
    if task in GROUPS["backward"] or task in GROUPS["realtime"]:
        choices = [f"{chr(65 + i)}. {value}" for i, value in enumerate(row["options"])]
        if not 0 <= row["gt"] < len(choices):
            raise ValueError(f"Invalid choice index for id {row['id']}")
        return [
            {
                "video": str(clips / f"{row['id']}.mp4"),
                "prompt": prompts["BR"].format(row["question"], "; ".join(choices) + ";"),
                "target": chr(65 + row["gt"]),
            }
        ]

    if task not in GROUPS["forward"] or not row.get("test_info"):
        raise ValueError(f"Invalid task or missing probes for id {row['id']}")
    result = []
    for index, test in enumerate(row["test_info"]):
        if task == "REC":
            query = f"How many times did they {row['activity']}?"
            target = str(test["count"])
        else:
            query = test["step"] if task == "SSR" else row["question"]
            target = {0: "No", 1: "Yes"}[int(test["type"])]
        result.append(
            {
                "video": str(clips / f"{row['id']}_{index}.mp4"),
                "prompt": prompts[task].format(query),
                "target": target,
            }
        )
    return result


def samples(root: Path, options: dict, window: str):
    data = root / "data"
    prompts = _prompts(root)
    annotations = json.loads((data / "ovo_bench_new.json").read_text(encoding="utf-8"))
    for row in annotations:
        if not str(row["id"]).isdecimal():
            raise ValueError(f"Expected numeric OVO-Bench ID, got {row['id']!r}")
        yield {
            "id": str(row["id"]),
            "task": row["task"],
            "probes": _probes(row, prompts, data / "chunked_videos"),
        }


def _correct(task: str, response: str, target: str) -> bool:
    # Preserve the released scorer's case-sensitive containment semantics.
    if task == "REC":
        return re.sub(r"\D", "", response) == target
    if task in ("SSR", "CRR"):
        return response == target[0] or target in response
    return target in response


def predict(sample: dict, model, scratch: Path, options: dict, window: str) -> dict:
    results = []
    task = sample["task"]
    for probe in sample["probes"]:
        clip = windows.ovo_prefix(Path(probe["video"]), scratch, window)
        response = model.generate(
            clip,
            probe["prompt"],
            use_audio=False,
            sample_fps=1.0,
            max_frames=128,
            timestamp_sampling="exact_fps",
            max_input_tokens=40960,
            max_new_tokens=32,
            num_beams=3,
            use_tts_template=False,
        ).strip()
        if not response:
            raise RuntimeError(f"Empty OVO-Bench response for {clip.name}")
        target = probe["target"]
        results.append(
            {"response": response, "target": target, "correct": _correct(task, response, target)}
        )
    return {"task": task, "probes": results}


def score(rows: list[dict], options: dict, window: str) -> dict:
    per_task = defaultdict(list)
    for row in rows:
        task = row["task"]
        for probe in row["probes"]:
            per_task[task].append(_correct(task, probe["response"], probe["target"]))
    subtasks = {name: 100 * sum(values) / len(values) for name, values in per_task.items()}
    # A limited run reports only the represented tasks and groups.
    groups = {}
    for name, tasks in GROUPS.items():
        values = [subtasks[t] for t in tasks if t in subtasks]
        if values:
            groups[name] = sum(values) / len(values)
    return {
        "score": sum(groups.values()) / len(groups),
        "groups": groups,
        "subtasks": subtasks,
        "rows": len(rows),
        "probes": sum(map(len, per_task.values())),
        "counts": {t: {"correct": sum(v), "total": len(v)} for t, v in per_task.items()},
    }
