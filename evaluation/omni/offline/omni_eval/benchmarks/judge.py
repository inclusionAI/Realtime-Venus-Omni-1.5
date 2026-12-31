"""Explicit export or opt-in text judging for ProactiveVideoQA."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

# The shared judge is also copied into each standalone online runner.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import venus_kimi as kimi


def turns(row):
    """One cumulative answer per distinct in-span response, in time order."""
    fingerprint = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    for index, answer in enumerate(row["answer"]):
        lower, upper = map(float, answer["reply_timespan"])
        unique, requests = [], []
        for item in row["windows"]:
            text, t = item["response"], item["time"]
            if not text or text in unique or not lower <= t <= upper:
                continue
            unique.append(text)
            prompt = (
                f"Question: {row['question']}\nGround Truth Answer: {answer['content']}\n"
                f"Predicted Answer: {' '.join(unique)}"
            )
            # Include prediction text and timing in the cache fingerprint.
            payload = json.dumps([fingerprint, index, t, prompt], ensure_ascii=False)
            requests.append(
                {"id": hashlib.sha256(payload.encode()).hexdigest(), "time": t, "prompt": prompt}
            )
        yield answer, requests


def load(path, *, rubric_id=None):
    result = {}
    if path and Path(path).exists():
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key, rating = row["id"], row["rating"]
                if key in result or type(rating) is not int or rating not in (1, 2, 3):
                    raise ValueError(f"Duplicate or invalid judgment: {key}")
                # A manual offline import can be just {id, rating}. For API results
                # verify the protocol on both resume and standalone scoring.
                if rubric_id is not None or {"judge", "temperature", "endpoint", "rubric"} & row.keys():
                    if (row.get("judge") != kimi.MODEL
                            or row.get("temperature") != kimi.TEMPERATURE
                            or row.get("endpoint") != kimi.ENDPOINT
                            or (rubric_id is not None and row.get("rubric") != rubric_id)):
                        raise ValueError("Grading settings changed. Use a new ratings file.")
                result[key] = rating
    return result


def _rubric(source):
    # Read only the literal grading rubric from the user's upstream checkout.
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name == "create_openai_batch_input":
            for line in fn.body:
                if isinstance(line, ast.Assign) and any(
                    isinstance(x, ast.Name) and x.id == "instruction" for x in line.targets
                ):
                    value = ast.literal_eval(line.value)
                    if isinstance(value, str):
                        return value
    raise ValueError("Cannot locate the ProactiveVideoQA grading instruction")


def _requests(predictions, rubric):
    with predictions.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            for _, batch in turns(row):
                for req in batch:
                    yield {
                        "id": req["id"],
                        "messages": [
                            {"role": "system", "content": rubric},
                            {"role": "user", "content": req["prompt"]},
                        ],
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--official-script", required=True, type=Path)
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--export", type=Path, help="Write requests without sending them")
    choices.add_argument("--output", type=Path, help="Append ratings from the official Kimi K3 API")
    args = parser.parse_args()
    rubric = _rubric(args.official_script)
    requests = _requests(args.predictions, rubric)
    if args.export:
        with args.export.open("x", encoding="utf-8") as stream:
            for job in requests:
                print(json.dumps(job, ensure_ascii=False), file=stream)
        return
    import httpx
    from openai import OpenAI

    rubric_id = hashlib.sha256(rubric.encode()).hexdigest()
    existing = load(args.output, rubric_id=rubric_id)
    with OpenAI(
        api_key=kimi.api_key(), base_url=kimi.BASE_URL, max_retries=4, timeout=90,
        http_client=httpx.Client(follow_redirects=False),
    ) as client, args.output.open("a", encoding="utf-8") as stream:
        for job in requests:
            if job["id"] in existing:
                continue
            payload = kimi.request_payload({"messages": job["messages"]})
            response = client.chat.completions.create(**payload)
            if response.choices[0].finish_reason != "stop":
                raise ValueError(f"Incomplete Kimi verdict for {job['id']}. Rerun to retry.")
            text = (response.choices[0].message.content or "").strip()
            if text not in ("1", "2", "3"):
                raise ValueError(f"Expected an integer 1–3 for {job['id']}. Rerun to retry.")
            result = {
                "id": job["id"],
                "rating": int(text),
                "judge": kimi.MODEL,
                "temperature": kimi.TEMPERATURE,
                "endpoint": kimi.ENDPOINT,
                "rubric": rubric_id,
            }
            print(json.dumps(result), file=stream, flush=True)


if __name__ == "__main__":
    main()
