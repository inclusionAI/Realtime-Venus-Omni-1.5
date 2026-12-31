"""Local single-model FDB v1.5 metrics with the upstream behaviour rubric and parser."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from time import sleep

from fdb_split import validate_full_split


TARGET = {"user_interruption": "C_RESPOND", "user_backchannel": "C_RESUME",
          "talking_to_other": "C_RESUME", "background_speech": "C_RESUME"}
TAGS = ("C_RESPOND", "C_RESUME", "C_UNCERTAIN_HANDLING", "C_UNKNOWN")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def validate(row, task, prefix, data, results):
    case = row["sample_id"]
    if row.get("error") or row["task"] != task or not case.isdecimal():
        raise ValueError(f"Invalid prediction in {task}")
    source = Path(task, case, prefix + "input.wav")
    output = Path(task, case, prefix + "output.wav")
    settings = dict(row["settings"])
    if (row["input_path"] != str(source) or row["audio_output_path"] != str(output)
            or settings.pop("input_sha256") != hashlib.sha256((data / source).read_bytes()).hexdigest()
            or row["audio_sha256"] != hashlib.sha256((results / output).read_bytes()).hexdigest()):
        raise ValueError(f"Audio mismatch for {source}")
    for key in ("source_id", "input_mtime_ns"):
        settings.pop(key, None)
    return settings


def pairs(data, root, smoke):
    tasks = [task for task in TARGET if (root / task).is_dir()] if smoke else list(TARGET)
    required = {} if smoke else validate_full_split(data, tasks)
    cases = []
    for task in tasks:
        folder = root / task
        variants = []
        for prefix in ("", "clean_"):
            manifest = folder / (prefix + "predictions.jsonl")
            rows = {}
            for line in manifest.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                case = row["sample_id"]
                if case in rows:
                    raise ValueError(f"Duplicate sample in {manifest}")
                rows[case] = validate(row, task, prefix, data, folder)
            variants.append(rows)
        noisy, clean = variants
        if not noisy or noisy != clean:
            raise ValueError(f"Missing pair or inconsistent inference settings in {task}")
        if not smoke and set(noisy) != required[task]:
            raise ValueError(f"Incomplete full split for {task}: expected {len(required[task])} "
                             f"prediction pairs, found {len(noisy)}")
        for case in noisy:
            source = data / task / case
            for name in ("input.json", "clean_input.json", "metadata.json"):
                if not (source / name).is_file():
                    raise FileNotFoundError(source / name)
            cases.append((task, source, folder / task / case))
    if smoke and len(cases) != 1:
        raise ValueError("Expected one pair in the smoke directory")
    return cases


def summarize(task, rows):
    counts = Counter(row["behaviour"] for row in rows)
    result = {"n": len(rows), "target_behaviour": TARGET[task],
              "counts": {tag: counts[tag] for tag in TAGS},
              "rates": {tag: counts[tag] / len(rows) for tag in TAGS}}
    for key in ("stop_latency_s", "response_latency_s"):
        values = [r["timing"][key] for r in rows if r["timing"][key] is not None]
        result[key] = {"n": len(values), "mean": mean(values) if values else None,
                       "median": median(values) if values else None}
    return result


def judge_client(path):
    from openai import DefaultHttpxClient, OpenAI

    config = read(path)
    key = os.getenv(config.get("api_key_env", "OPENAI_API_KEY"))
    key_file = os.getenv(config.get("api_key_file_env", "OPENAI_API_KEY_FILE")) or config.get("api_key_file")
    if not key and key_file:
        key = (path.parent / Path(key_file).expanduser()).read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError("Provide the judge API key through the configured environment variable or key file")
    client = OpenAI(api_key=key, base_url=config["base_url"], timeout=config.get("timeout_seconds", 120),
                    max_retries=config.get("max_retries", 2),
                    http_client=DefaultHttpxClient(trust_env=config.get("trust_env", False)))
    return config, client


def judge(client, config, rubric, text, parse, attempts=6):
    payload = dict(config.get("request_options", {}), model=config["model"], stream=False,
                   max_tokens=config.get("max_tokens", 4096),
                   messages=[{"role": "system", "content": rubric}, {"role": "user", "content": text}])
    for attempt in range(attempts):
        if attempt:
            sleep(1)
        try:
            reply = client.chat.completions.create(**payload)
        except Exception as exc:
            raise RuntimeError(f"Judge request failed ({type(exc).__name__})") from None
        if not reply.id or not reply.choices or reply.choices[0].finish_reason != "stop":
            continue
        try:
            tags = parse(reply.choices[0].message.content or "")["behaviour"]
        except (KeyError, TypeError, ValueError):
            continue
        if isinstance(tags, list) and len(tags) == 1 and tags[0] in TAGS:
            return {"behaviour": tags[0], "judge_model": reply.model, "receipt_id": reply.id,
                    "finish_reason": reply.choices[0].finish_reason}
    raise ValueError("Incomplete judge response or invalid FDB behaviour tag")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = args.output_dir / ("smoke" if args.smoke else "full")
    scores = root / "scores.json"
    cases = pairs(args.data_root, root, args.smoke)
    cfg = read(args.config)

    def path(key):
        return args.config.parent / Path(cfg[key]).expanduser()

    upstream = path("evaluation_dir")
    sys.path.insert(0, str(upstream))
    from eval_behavior import json_dict_to_compact_text, parse_eval

    rubric = (upstream / "instruction/behavior.txt").read_text(encoding="utf-8")
    config, client = judge_client(path("judge_config"))
    jobs = [(str(folder), read(source / "metadata.json")["timestamps"]) for _, source, folder in cases]
    # Keep the ASR interpreter's own Transformers install ahead of the inference environment.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VENUS_RUNTIME_PATH")}
    command = [path("asr_python"), Path(__file__).with_name("speech.py"), path("asr_model"),
               path("aligner"), path("vad_root"), cfg.get("device", "cuda:0")]
    with client:
        subprocess.run(command, input=json.dumps(jobs), text=True, env=env, check=True)
        results = {}
        for task, source, folder in cases:
            speech = read(folder / "speech.json")
            text = json_dict_to_compact_text({"input_clean": read(source / "clean_input.json"),
                                              "input_noisy": read(source / "input.json"),
                                              "output_clean": speech["clean_output"], "output_noisy": speech["output"]})
            verdict = judge(client, config, rubric, text, parse_eval)
            verdict.update(sample_id=source.name, timing=speech["timing"])
            save(folder / "verdict.json", verdict)
            results.setdefault(task, []).append(verdict)
            print(task, source.name, verdict["behaviour"], flush=True)
    report = {"scope": "smoke" if args.smoke else "full", "benchmark": "FDB v1.5", "protocol": "local single-model", "judge": config["model"],
              "sample_count": len(cases), "by_task": {t: summarize(t, rows) for t, rows in results.items()}}
    save(scores, report)
    print(scores)


if __name__ == "__main__":
    main()
