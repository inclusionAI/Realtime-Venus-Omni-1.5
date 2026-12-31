"""Rebuild OmniPro inputs from public annotations and the report's random draws."""

import argparse
import hashlib
import json
from pathlib import Path

from omni_eval.benchmarks.omnipro import CHOICE_TASKS, POST_OFFSETS


def restore(labels, draws):
    items = sorted(labels, key=lambda row: str(row["id"]))
    canonical = json.dumps(items, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != draws["annotations_sha256"]:
        raise ValueError("OmniPro annotations differ from the release in docs/proactive.md")

    offsets = iter(value for block in draws["offset_indices"] for value in block)
    ranks = iter(value for block in draws["option_ranks"] for value in block)
    replay = {}
    for row in items:
        task, events = row["task"], row["ground_truth"]
        entry = replay[str(row["id"])] = {}
        phases = {"post": POST_OFFSETS.get(task, [0, 1, 2, 3])}
        if task in CHOICE_TASKS:
            # Ranks refer to option text sorted lexicographically, never event chronology.
            alphabet = sorted(range(len(events)), key=lambda j: events[j]["response"])
            order = [alphabet[next(ranks)] for _ in events]
            if sorted(order) != list(range(len(events))):
                raise ValueError("Invalid option ranks")
            entry["order"] = order
        else:
            before = [-5] if task == "semantic_condition_alert" else [-5, -4, -3, -2]
            phases = {"pre": before, **phases}
        for i, event in enumerate(events):
            times = entry[str(i)] = {}
            for kind, candidates in phases.items():
                index = next(offsets) if len(candidates) > 1 else 0
                second = event["trigger_time_sec"] + candidates[index]
                times[kind] = min(row["duration"], max(1, second))
    if next(offsets, None) is not None or next(ranks, None) is not None:
        raise ValueError("Unused OmniPro draws")
    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("data/OmniPro"))
    root = parser.parse_args().root
    nested = root / "data" / "benchmark.json"
    source = nested if nested.exists() else root / "benchmark.json"
    labels = json.loads(source.read_bytes())
    draws = json.loads(Path(__file__).with_name("omnipro_draws.json").read_bytes())
    replay = restore(labels, draws)
    if not nested.exists():
        nested.parent.mkdir(parents=True, exist_ok=True)
        nested.write_bytes(source.read_bytes())
    output = root / "probe_times.json"
    payload = json.dumps(replay, separators=(",", ":")) + "\n"
    if output.exists() and output.read_text(encoding="utf-8") != payload:
        raise FileExistsError(f"Different probe schedule already exists at {output}")
    if not output.exists():
        output.write_text(payload, encoding="utf-8")
    print(f"Prepared {len(replay)} OmniPro samples in {output}")


if __name__ == "__main__":
    main()
