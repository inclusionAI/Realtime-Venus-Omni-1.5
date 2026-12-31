"""Report Omni-Life r3.4 Streaming scores."""

import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path


PROTOCOL_SHA256 = "__VENUS_SHA256_079__"



def full_correct_bounds(case, capture, score, semantic_choices):
    if capture is None or capture.get("capture_complete") is not True:
        return 0, 1
    replies = capture["replies"]
    if sum(reply.get("phase") == "post_video" for reply in replies) > 1:
        return 0, 0
    outcome = score(case, capture)["full_correct"]
    if outcome is not None:
        return int(outcome), int(outcome)
    pending = [index for index, reply in enumerate(replies) if reply.get("verdict") == "pending"]
    if not pending:
        return 0, 1
    candidates = [
        [{"verdict": "extraneous"}] + [fields for fields, _ in semantic_choices(case, replies[index])]
        for index in pending
    ]
    possible = set()
    for assignment in product(*candidates):
        resolved = [dict(reply) for reply in replies]
        for index, decision in zip(pending, assignment, strict=True):
            resolved[index].update(decision)
        agreed = score(case, {**capture, "replies": resolved, "semantic_review_complete": True})
        if agreed["full_correct"] is None:
            return 0, 1
        possible.add(int(agreed["full_correct"]))
        if len(possible) == 2:
            return 0, 1
    return min(possible), max(possible)


def summarize(cases, records, score, semantic_choices):
    unknown = records.keys() - cases.keys()
    if unknown:
        raise ValueError(f"Unrecognized scene IDs: {', '.join(sorted(unknown))}")
    stats = {group: Counter() for group in ("all", "active", "silence")}
    for case_id, case in cases.items():
        capture = records.get(case_id)
        group = "active" if case["required_events"] or case.get("terminal_count") else "silence"
        low, high = full_correct_bounds(case, capture, score, semantic_choices)
        for key in ("all", group):
            counter = stats[key]
            counter["scenes"] += 1
            counter["captured"] += capture is not None and capture.get("capture_complete") is True
            counter["correct_min"] += low
            counter["correct_max"] += high
    for counter in stats.values():
        if not counter["scenes"]:
            continue
        counter["undetermined"] = counter["correct_max"] - counter["correct_min"]
        counter["determined"] = counter["scenes"] - counter["undetermined"]
        counter["full_correct_pct_min"] = round(100 * counter["correct_min"] / counter["scenes"], 6)
        counter["full_correct_pct_max"] = round(100 * counter["correct_max"] / counter["scenes"], 6)
    return {"dataset": "20261126-r3.4", "main": stats}


def require_digest(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True, help="Official codes/OmniLife directory")
    parser.add_argument("--captures", type=Path, required=True, help="Omni-Life adjudicated captures JSON")
    args = parser.parse_args()
    protocol = args.benchmark / "omni-life-data/protocol/streaming-scoring.json"
    require_digest(protocol, PROTOCOL_SHA256)
    from omnilife_protocol import REVIEW_HASH, SCORER_HASH
    code = Path(__file__).resolve().parent / "omnilife_protocol"
    require_digest(code / "score_streaming.py", SCORER_HASH)
    require_digest(code / "semantic.py", REVIEW_HASH)
    from omnilife_protocol.score_streaming import score
    from omnilife_protocol.semantic import semantic_choices

    cases = json.loads(protocol.read_text(encoding="utf-8"))["cases"]
    submitted = json.loads(args.captures.read_text(encoding="utf-8"))
    records = submitted.get("records", submitted)
    print(json.dumps(summarize(cases, records, score, semantic_choices), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
