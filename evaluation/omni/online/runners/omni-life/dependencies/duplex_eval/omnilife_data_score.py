"""Project the pinned Omni-Life r3.4 streaming inputs and score native captures."""

import argparse
import csv
from collections import Counter
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import threading
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener
import wave
import zipfile

from omnilife_native_worker import PROTOCOL
from run_queue import JUDGE_SCHEMA
from venus_kimi import ENDPOINT, MODEL, TEMPERATURE, RejectRedirects, api_key, request_payload


BENCHMARK = Path("__VENUS_BENCHMARK_ROOT__")
AUDIO_INDEX = BENCHMARK / "sources/OmniLife/task_audio/index.json"
DATASET = "20261126-r3.4"
DATASET_REVISION = "240f26d391734b2d00538f30e6a551645ab9a80a"
TOKEN_BUDGETS = (4096, 8192, 16384)
MINIMUM_REQUEST_INTERVAL = 3.0
RETRY_STATUSES = (429, 500, 502, 503)
HTTP_RETRY_DELAYS = (15, 30, 60, 120, 120)
SCENES_HASH = "__VENUS_SHA256_078__"
PROTOCOL_HASH = "__VENUS_SHA256_079__"
SEMANTIC_HASH = "__VENUS_SHA256_080__"
AUDIO_INDEX_HASH = "__VENUS_SHA256_083__"
PROMPT_HASH = "__VENUS_SHA256_084__"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_hash(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Artifact digest mismatch: {path}")


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def bound_file(root, relative):
    resolved = (root.resolve() / relative).resolve()
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file() or resolved.stat().st_size <= 0:
        raise ValueError(f"Invalid benchmark input {relative!r} in {root}")
    return resolved


def required_events(case):
    events = case["required_events"]
    terminal = case.get("terminal_count")
    return [*events, terminal] if terminal else events


def load_cases(dataset, expected=PROTOCOL_HASH):
    path = dataset / "protocol/streaming-scoring.json"
    require_hash(path, expected)
    cases = read_json(path)["cases"]
    totals = (len(cases), sum(not required_events(case) for case in cases.values()),
              sum(len(required_events(case)) for case in cases.values()))
    if totals != (400, 103, 500):
        raise ValueError(f"Unexpected streaming population: {totals}")
    return cases


def project(args, *, protocol_hash=PROTOCOL_HASH, scenes_hash=SCENES_HASH,
            audio_index_hash=AUDIO_INDEX_HASH, prompt_hash=PROMPT_HASH):
    cases = load_cases(args.dataset, protocol_hash)
    require_hash(args.code / "streaming-system-cf65a7b1.txt", prompt_hash)
    require_hash(args.dataset / "scenes.csv", scenes_hash)
    require_hash(args.audio_index, audio_index_hash)
    audio = read_json(args.audio_index)["cases"]
    if cases.keys() != audio.keys():
        raise ValueError("Speech audio index and streaming case IDs differ")

    wav_checks = {}
    catalog = {}
    with zipfile.ZipFile(args.dataset / "media.zip") as archive, (args.dataset / "scenes.csv").open(
        encoding="utf-8-sig", newline=""
    ) as manifest:
        for scene in csv.DictReader(manifest):
            key = scene["case_id"]
            case, sample = cases[key], audio[key]
            if key in catalog or case["task_zh"] != scene["task_zh"] or sample["task_zh"] != scene["task_zh"]:
                raise ValueError(f"Duplicate scene or inconsistent task for {key}")
            wav = bound_file(args.audio_index.parent.parent, sample["wav"])
            identity = (sample["sha256"], sample["samples"])
            if wav not in wav_checks:
                require_hash(wav, sample["sha256"])
                with wave.open(str(wav), "rb") as stream:
                    if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(),
                            stream.getnframes(), stream.getcomptype()) != (1, 2, 16000, sample["samples"], "NONE"):
                        raise ValueError(f"Unexpected task audio format for {key}")
                wav_checks[wav] = identity
            if wav_checks[wav] != identity:
                raise ValueError(f"Inconsistent duplicate WAV identity for {key}")
            video = bound_file(args.dataset, scene["video_path"])
            member = archive.getinfo(scene["video_path"])
            if video.stat().st_size != member.file_size:
                raise ValueError(f"Video size differs from official archive for {key}")
            catalog[key] = {
                "case_id": key,
                "task": scene["task_zh"],
                "video_path": str(video),
                "video_size": member.file_size,
                "video_crc32": f"{member.CRC:08x}",
                "media_end_s": case["media_end_s"],
                "annotation_end_s": case["annotation_end_s"],
                "task_wav_path": str(wav),
                "task_wav_sha256": sample["sha256"],
                "task_wav_samples": sample["samples"],
            }
    if catalog.keys() != cases.keys() or len(wav_checks) != 331:
        raise ValueError("Streaming projection has incomplete video or speech coverage")
    write_text(args.out, "".join(encode(row) + "\n" for row in catalog.values()))
    receipt = {
        "dataset": DATASET, "revision": DATASET_REVISION, "cases": len(catalog),
        "speech_wavs_verified": len(wav_checks), "all_video_sizes_verified": True,
        "protocol_sha256": protocol_hash, "scenes_sha256": scenes_hash,
        "task_audio_index": str(args.audio_index.resolve()),
        "task_audio_index_sha256": audio_index_hash, "text_prompt_sha256": prompt_hash,
        "catalog_sha256": file_hash(args.out),
    }
    write_json(args.out.with_suffix(".manifest.json"), receipt)
    print(encode(receipt), flush=True)


def read_predictions(path, cases):
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["case_id"]
            if row.get("capture_protocol") != PROTOCOL:
                raise ValueError(f"Capture {key} requires a fresh Omni-Life source-only inference run")
            if key in records or key not in cases:
                raise ValueError(f"Duplicate or unknown prediction case: {key}")
            if row["capture_complete"] is not True or type(row["eof_opportunity"]) is not bool:
                raise ValueError(f"Incomplete capture or missing EOF state for {key}")
            previous = (0, -1)
            post = 0
            replies = []
            for reply in row["replies"]:
                text = reply["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Empty reply in capture for {key}")
                if reply["phase"] == "video":
                    ts = reply["video_s"]
                    case = cases[key]
                    limit = min(case["media_end_s"], case["annotation_end_s"] + 0.25)
                    if type(ts) not in (int, float) or not math.isfinite(ts) or not 0 <= ts <= limit:
                        raise ValueError(f"Invalid video timing in capture for {key}")
                    position = (0, ts)
                    replies.append(dict(phase="video", video_s=ts, text=text))
                elif reply["phase"] == "post_video":
                    post += 1
                    if not row["eof_opportunity"] or reply["turn"] != post:
                        raise ValueError(f"Invalid EOF turn in capture for {key}")
                    position = (1, post)
                    replies.append(dict(phase="post_video", turn=post, text=text))
                else:
                    raise ValueError(f"Unknown reply phase for {key}")
                if position < previous:
                    raise ValueError(f"Replies are out of order for {key}")
                previous = position
            records[key] = dict(capture_complete=True, eof_opportunity=row["eof_opportunity"], replies=replies)
    if records.keys() != cases.keys():
        raise ValueError(f"Prediction file covers {len(records)}/{len(cases)} streaming scenes")
    return records


def judge_payload(messages):
    return dict(model=MODEL, messages=messages, temperature=TEMPERATURE,
                max_tokens=TOKEN_BUDGETS[0])


def request_key(payload):
    identity = dict(schema=JUDGE_SCHEMA, endpoint=ENDPOINT, payload=payload)
    return hashlib.sha256(encode(identity).encode("utf-8")).hexdigest()


def choices_from_text(content, maximum):
    match = re.fullmatch(r"\s*(-?\d{1,8})\s*[.。]?\s*", content) if isinstance(content, str) else None
    if not match or not -1 <= int(match[1]) <= maximum:
        return None
    return int(match[1])


def retry_after_seconds(headers):
    value = headers.get("Retry-After")
    if not value:
        return 0.0
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            return 0.0


class RequestBudget:
    def __init__(self, limit):
        self.limit = limit
        self.started = 0

    def reserve(self):
        if self.exhausted():
            return False
        self.started += 1
        return True

    def exhausted(self):
        return self.limit is not None and self.started >= self.limit


class KimiJudge:
    def __init__(self, credential, budget):
        self.credential = credential
        self.opener = build_opener(RejectRedirects())
        self.budget = budget
        self.last_start = -math.inf
        self.blocked = None

    def request(self, payload):
        req = Request(ENDPOINT, data=encode(request_payload(payload)).encode("utf-8"), headers={
            "Content-Type": "application/json", "Authorization": "Bearer " + self.credential,
        })
        for attempt in range(len(HTTP_RETRY_DELAYS) + 1):
            if self.blocked:
                return None, self.blocked
            if self.budget.exhausted():
                return None, {"reason": "judge_request_limit"}
            time.sleep(max(0.0, self.last_start + MINIMUM_REQUEST_INTERVAL - time.monotonic()))
            if not self.budget.reserve():
                return None, {"reason": "judge_request_limit"}
            self.last_start = time.monotonic()
            try:
                with self.opener.open(req, timeout=180) as response:
                    return json.load(response), None
            except HTTPError as error:
                detail = {"reason": f"judge_http_{error.code}", "http_status": error.code}
                retry_after = retry_after_seconds(error.headers or {})
                error.close()
                if error.code in (401, 403):
                    self.blocked = dict(detail, reason="judge_auth_rejected")
                    return None, self.blocked
                if error.code not in RETRY_STATUSES or attempt == len(HTTP_RETRY_DELAYS):
                    if error.code == 429:
                        self.blocked = detail
                    return None, detail
                delay = max(HTTP_RETRY_DELAYS[attempt], retry_after)
                if delay > 900:
                    self.blocked = dict(detail, reason="judge_retry_after_too_long")
                    return None, self.blocked
                if self.budget.exhausted():
                    return None, detail
                time.sleep(delay)
            except (URLError, TimeoutError, OSError, ValueError) as error:
                return None, {"reason": type(error).__name__}

    def evaluate(self, key, job):
        for budget in TOKEN_BUDGETS:
            result, error = self.request(dict(job["payload"], max_tokens=budget))
            if error is not None:
                return error
            try:
                model, response_id = result.get("model"), result.get("id")
                choice = result["choices"][0]
                content = choice["message"].get("content")
                finish = choice.get("finish_reason")
            except (AttributeError, KeyError, IndexError, TypeError):
                return {"reason": "invalid_judge_response"}
            if not isinstance(model, str) or model.casefold() != MODEL.casefold():
                self.blocked = {"reason": "unexpected_judge_identity", "model": model if isinstance(model, str) else None}
                return self.blocked
            if not isinstance(response_id, str) or not response_id:
                return {"reason": "invalid_judge_response_id", "model": model}
            decision = choices_from_text(content, job["maximum"])
            if finish == "stop" and decision is not None:
                return dict(schema=JUDGE_SCHEMA, request_key=key, requested_model=MODEL, model=model,
                            endpoint=ENDPOINT, temperature=TEMPERATURE,
                            content=content, decision=decision, response_id=response_id,
                            finish_reason=finish, max_tokens=budget, usage=result.get("usage"))
            if finish != "length":
                break
        return dict(reason="invalid_judge_output", model=model, response_id=response_id, finish_reason=finish)


def cached_receipt(path, key, maximum):
    receipt = read_json(path)
    if (receipt.get("schema") != JUDGE_SCHEMA or receipt.get("request_key") != key
            or receipt.get("requested_model") != MODEL or receipt.get("endpoint") != ENDPOINT
            or receipt.get("temperature") != TEMPERATURE
            or str(receipt.get("model")).casefold() != MODEL.casefold()
            or receipt.get("finish_reason") != "stop" or not receipt.get("response_id")
            or type(receipt.get("decision")) is not int
            or choices_from_text(receipt.get("content"), maximum) != receipt["decision"]):
        raise ValueError(f"Invalid cached Kimi-K3 receipt {key}")
    return receipt


def judge_jobs(args, jobs):
    if not jobs:
        return {}
    cache = args.judge_cache or args.out / "judge_receipts"
    cache.mkdir(parents=True, exist_ok=True)
    budget = RequestBudget(args.max_new_requests)
    client = None if args.offline else KimiJudge(api_key(), budget)
    answers = {}
    with (cache / ".transport.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for key, job in jobs.items():
            path = cache / (key + ".json")
            if path.is_file():
                receipt = cached_receipt(path, key, job["maximum"])
            elif client is None:
                receipt = {"reason": "offline"}
            elif client.blocked:
                receipt = client.blocked
            elif budget.exhausted():
                receipt = {"reason": "judge_request_limit"}
            else:
                receipt = client.evaluate(key, job)
                if "decision" in receipt:
                    write_json(path, receipt)
            answers[key] = receipt
    decided = sum("decision" in receipt for receipt in answers.values())
    print(f"Omni-Life semantic receipts {decided}/{len(jobs)}", flush=True)
    return answers


def event_diagnostics(cases, captures, results):
    totals = Counter()
    for key, case in cases.items():
        result = results[key]
        capture = captures[key]
        totals["replies"] += len(capture["replies"])
        totals["required_events"] += len(required_events(case))
        if result["status"] not in {"scored", "unobservable_eof"}:
            continue
        hits = [event for event in result["events"] if event["status"] == "hit"]
        totals["hit_events"] += len(hits)
        totals["known_events"] += sum(event["status"] != "unobservable_eof" for event in result["events"])
        matched = {i for event in hits for i in event["replies"]}
        totals["matched_replies"] += len(matched)
        totals["known_replies"] += len(capture["replies"])
    precision = totals["matched_replies"] / max(totals["replies"], 1) if (
        totals["known_replies"] == totals["replies"]
    ) else None
    recall = totals["hit_events"] / totals["required_events"] if totals["known_events"] == totals["required_events"] else None
    f1 = (2 * precision * recall / (precision + recall) if precision + recall else 0.0) if (
        precision is not None and recall is not None
    ) else None
    return {**totals, "required_event_recall": recall, "matched_reply_precision": precision, "harmonic_f1": f1,
            "definition": "r3.4 diagnostic. Reply precision counts unique consumed required replies. "
                          "Event recall counts matched required events including terminal counts. "
                          "F1 is their harmonic mean. r3.4 can match multiple replies to one event or fuse final events."}


def score_capture(case, capture, official_score):
    if any(reply["phase"] == "post_video" and reply["turn"] != 1 for reply in capture["replies"]):
        return dict(status="multiple_post_video_turns", full_correct=False, count_accuracy=None)
    return official_score(case, capture)


def score_run(args):
    cases = load_cases(args.dataset)
    rubric_path = args.dataset / "protocol/semantic-judge.json"
    require_hash(rubric_path, SEMANTIC_HASH)
    sys.path.insert(0, str(args.code))
    from omnilife_protocol import SCORER_HASH, REVIEW_HASH
    require_hash(args.code / "omnilife_protocol/score_streaming.py", SCORER_HASH)
    require_hash(args.code / "omnilife_protocol/semantic.py", REVIEW_HASH)
    from omnilife_protocol.score_streaming import score as official_score
    from omnilife_protocol.semantic import judge_messages, semantic_choices
    from streaming_scores import summarize

    rubric = read_json(rubric_path)["rules_zh"]
    smoke_cases = getattr(args, "smoke_cases", None)
    if smoke_cases:
        if len(set(smoke_cases)) != 2 or not set(smoke_cases) <= cases.keys():
            raise ValueError("Expected two distinct Omni-Life smoke scenes")
        cases = {key: cases[key] for key in smoke_cases}
        if sum(bool(required_events(case)) for case in cases.values()) != 1:
            raise ValueError("Smoke scoring needs one active and one silent scene")
    captures = read_predictions(args.predictions, cases)
    jobs = {}
    targets = {}
    for key, capture in captures.items():
        case = cases[key]
        for i, reply in enumerate(capture["replies"]):
            choices = semantic_choices(case, reply)
            if not choices:
                reply["verdict"] = "extraneous"
                continue
            payload = judge_payload(judge_messages(case, reply, choices, rubric))
            request = request_key(payload)
            jobs[request] = dict(payload=payload, maximum=len(choices))
            targets[key, i] = (request, choices)
    write_json(args.out / "judge_requests.json", jobs)
    answers = judge_jobs(args, jobs)
    write_json(args.out / "judge_decisions.json", answers)
    for (key, i), (request, choices) in targets.items():
        decision = answers[request].get("decision")
        reply = captures[key]["replies"][i]
        if decision == 0:
            reply["verdict"] = "extraneous"
        elif decision is None or decision == -1:
            reply["verdict"] = "pending"
        else:
            reply.update(choices[decision - 1][0])
    def score(case, capture):
        return score_capture(case, capture, official_score)

    results = {}
    for key, capture in captures.items():
        capture["semantic_review_complete"] = all(reply["verdict"] != "pending" for reply in capture["replies"])
        results[key] = score(cases[key], capture)
    write_json(args.out / "captures.json", {"records": captures})
    write_json(args.out / "per_scene.json", results)
    summary = summarize(cases, captures, score, semantic_choices)
    terminal_scores = [result["count_accuracy"] for key, result in results.items() if cases[key].get("terminal_count")]
    terminal_known = [result for result in terminal_scores if result is not None]
    judged = [receipt for receipt in answers.values() if "decision" in receipt]
    summary.update(
        scope="smoke" if smoke_cases else "full",
        dataset_revision=DATASET_REVISION, streaming_protocol_sha256=PROTOCOL_HASH,
        capture_protocol=PROTOCOL,
        semantic_rubric_sha256=SEMANTIC_HASH, official_scorer_sha256=SCORER_HASH,
        reference_review_sha256=REVIEW_HASH, predictions_sha256=file_hash(args.predictions),
        judge_requested=MODEL, judge_receipt_schema=JUDGE_SCHEMA,
        judge_endpoint=ENDPOINT, judge_temperature=TEMPERATURE,
        judge_returned=dict(Counter(receipt["model"] for receipt in judged)), receipt_status=dict(Counter(
            ans.get("reason", "semantic_pending" if ans.get("decision") == -1 else "reviewed")
            for ans in answers.values()
        )), captured_cases=len(captures), unique_semantic_requests=len(jobs),
        semantic_review_complete=all(capture["semantic_review_complete"] for capture in captures.values()),
        final_count={"cases": len(terminal_scores), "known": len(terminal_known), "hits": sum(terminal_known),
                     "accuracy": sum(terminal_known) / len(terminal_scores)
                     if terminal_scores and len(terminal_known) == len(terminal_scores) else None},
        event_diagnostics=event_diagnostics(cases, captures, results),
    )
    write_json(args.out / "streaming_summary.json", summary)
    print(encode({"main": summary["main"], "judge_returned": summary["judge_returned"],
                  "receipt_status": summary["receipt_status"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=BENCHMARK / "sources/OmniLife")
    parser.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[1])
    commands = parser.add_subparsers(dest="command", required=True)
    projection = commands.add_parser("project")
    projection.add_argument("--out", type=Path, required=True)
    projection.add_argument("--audio-index", type=Path, default=AUDIO_INDEX)
    projection.set_defaults(run=project)
    scorer = commands.add_parser("score")
    scorer.add_argument("--out", type=Path, required=True)
    scorer.add_argument("--predictions", type=Path, required=True)
    scorer.add_argument("--judge-cache", type=Path, help="Directory for validated Kimi-K3 receipts")
    scorer.add_argument("--max-new-requests", type=int, help="Cap new HTTP requests for a scoring smoke check")
    scorer.add_argument("--offline", action="store_true")
    scorer.add_argument("--smoke-cases", nargs=2, metavar=("SILENT", "ACTIVE"))
    scorer.set_defaults(run=score_run)
    args = parser.parse_args()
    if args.run is score_run and args.max_new_requests is not None and args.max_new_requests < 0:
        scorer.error("--max-new-requests must be nonnegative")
    args.run(args)


if __name__ == "__main__":
    main()
