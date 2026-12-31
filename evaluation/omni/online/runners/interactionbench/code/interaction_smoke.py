"""Small, gold-free InteractionBench runs using the pinned split and judge."""

import hashlib
import json


def smoke_ids(items, limit):
    """Pick short open-ended A and B items that exceed both history windows."""
    if limit not in (1, 2, 3, 4):
        raise ValueError("Invalid InteractionBench smoke limit")
    ids = []
    for kind in "ABC"[:limit]:
        candidates = [row for row in items if row["time_type"] == kind and len(row["units"]) >= 20]
        if limit <= 2:
            preferred = [row for row in candidates
                         if not row.get("mcq_options_present") and len(row["units"]) >= 28]
            candidates = preferred or candidates
        ids.append(min(candidates, key=lambda row: len(row["units"]))["item_id"])
    return ids


def read(path):
    return json.loads(path.read_bytes())


def verify_predictions(directory, catalog, spec, *, memory):
    receipt = read(directory / "COMPLETE.json")
    ids = receipt["item_ids"]
    if (len(ids) != receipt["items"] or len(ids) != len(set(ids))
            or len(ids) not in ((1, 2, 3, 4) if memory else (1, 2, 3))
            or receipt["checkpoint_sha256"] != spec["checkpoint_sha256"]):
        raise ValueError("Incomplete or mismatched InteractionBench smoke receipt")
    items = {item["item_id"]: item for item in catalog["items"]}
    if ids[:3] != smoke_ids(catalog["items"], len(ids)):
        raise ValueError("Unexpected InteractionBench smoke selection")
    if memory and len(ids) > 2 and not (directory / "HISTORY_ACTIONS_VERIFIED.json").is_file():
        raise ValueError("The extended smoke run must verify answer archival")
    paths = [directory / (hashlib.sha256(item.encode()).hexdigest() + ".json") for item in ids]
    actual = {path for path in directory.glob("*.json")
              if path.name not in {"COMPLETE.json", "PROGRESS.json", "HISTORY_ACTIONS_VERIFIED.json"}}
    if set(paths) != actual:
        raise ValueError("Smoke predictions differ from the recorded item IDs")
    rows = []
    for item_id, path in zip(ids, paths):
        row = read(path)
        if (row["item_id"] != item_id or item_id not in items or row["model"] != spec["role"]
                or row["complete"] is not True or row["protocol"] != receipt["native_protocol"]
                or row["GT_not_in_inference_input"] is not True or row["session_reset"]["visual_fps"] != 2
                or row["n_polls"] != len(items[item_id]["units"]) or len(row["history"]) != row["n_polls"]
                or ("memory_stats" in row) != memory):
            raise ValueError(f"Unverified InteractionBench smoke prediction for {item_id}")
        rows.append(row)
    return rows


def score_smoke(official, root, directory, catalog, model, role, *, memory=False):
    from venus_merged import merged_manifest

    spec = read(root / "RUN_CONFIG.json")
    if (spec["checkpoint_sha256"] != merged_manifest(model)["checkpoint_sha256"]
            or spec["input_catalog_sha256"] != official["sha"](catalog)
            or (spec["role"], spec["fps"], spec["chunk_ms"], spec["window_s"])
            != (role, 2, 500, 12 if memory else 8)):
        raise ValueError("The smoke predictions belong to another checkpoint, catalog or profile")
    rows = verify_predictions(directory, read(catalog), spec, memory=memory)
    ids = [row["item_id"] for row in rows]
    _, items, evaluation, judgebase, judgeapi = official["sources"]()
    if not set(ids) <= items.keys():
        raise ValueError("Unknown InteractionBench smoke item")
    work = root / "smoke_scoring"
    work.mkdir(exist_ok=True)
    predictions = work / "preds.jsonl"
    selection = work / "items.txt"
    predictions.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    selection.write_text("".join(item_id + "\n" for item_id in ids))
    judge = official["make_judge"](judgeapi, judgebase, work)
    cfg = evaluation.EvalConfig(
        predictions=str(predictions), data=str(official["DATA"]),
        mcq_key=str(official["DATA"] / "mcq/mcq_key_v4.jsonl"), items=str(selection), skip_missing=False,
        judge=judge.name, judge_cache=str(judge.cache_path), judge_prompt="v2",
        delta=5., pre_tol=1., use_gate=False)
    summary, records = evaluation.evaluate(cfg, judge=judge)
    if len(records) != len(ids) or {record["item_id"] for record in records} != set(ids):
        raise RuntimeError("Scoring did not cover the InteractionBench smoke items")
    evaluation.write_outputs(work / "scores", summary, records)
    report = dict(scope="smoke", items=len(ids), item_ids=ids, overall=summary["overall"])
    path = root / "SMOKE_SCORE.json"
    official["atomic"](path, report)
    print(path, json.dumps(report, ensure_ascii=False, allow_nan=False))
