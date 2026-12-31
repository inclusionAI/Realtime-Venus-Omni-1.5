"""Score the captured calls with the public FDB v3 scorer and GPT-4o."""

import argparse
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace

from prepare_data import GOLD_SHA256, UPSTREAM_FILES, load_gold, result_lock, validate_recording, write_json


MODEL = "gpt-4o-2024-11-20"

INVALID_CALL = {"function": "__invalid_delegate__", "args": {}}


def unpack_calls(value):
    if isinstance(value, list):
        return [call for item in value for call in unpack_calls(item)]
    if isinstance(value, dict):
        name = value.get("name", value.get("function"))
        arguments = value.get("arguments", value.get("parameters", {}))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = None
        if isinstance(name, str) and name.strip() and isinstance(arguments, dict):
            return [{"function": name.strip(), "args": arguments}]
    return [INVALID_CALL.copy()]


def parse_calls(delegates):
    calls = []
    decoder = json.JSONDecoder()
    for delegate in delegates:
        text = delegate.strip()
        if not text:
            calls.append(INVALID_CALL.copy())
        while text:
            try:
                value, end = decoder.raw_decode(text)
            except ValueError:
                calls.append(INVALID_CALL.copy())
                break
            calls.extend(unpack_calls(value))
            text = text[end:].lstrip()
    return calls


def load_scorer(upstream, module):
    relative = f"v3/{module}.py"
    source = upstream / relative
    if hashlib.sha256(source.read_bytes()).hexdigest() != UPSTREAM_FILES[relative]:
        raise ValueError(f"Scorer fingerprint differs from the published FDB v3 release: {relative}")
    spec = importlib.util.spec_from_file_location(module, source)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    return scorer


def disable_rule_fallback(*_args):
    failure = sys.exception()
    status = getattr(failure, "status_code", None)
    reason = f"HTTP {status}" if isinstance(status, int) else type(failure).__name__
    raise RuntimeError(f"GPT-4o did not return a valid verdict ({reason}). Check access and retry scoring.") from None


class Judge:
    def __init__(self):
        from openai import OpenAI

        self.client = OpenAI(timeout=60, max_retries=4)
        self.called = False
        self.complete = lru_cache(maxsize=512)(self.complete)

    def create(self, *, model, messages, **options):
        if model != "gpt-4o" or len(messages) != 1 or messages[0]["role"] != "user":
            raise ValueError("Unexpected call from the public FDB v3 argument judge")
        prompt = messages[0]["content"]
        result = self.complete(prompt, json.dumps(options, sort_keys=True))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=result))])

    def complete(self, prompt, options):
        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            **json.loads(options),
        )
        choice = response.choices[0]
        if response.model != MODEL or choice.finish_reason != "stop":
            raise ValueError("Expected a complete response from the pinned GPT-4o snapshot")
        result = choice.message.content.strip()
        if result.startswith("```") and result.endswith("```"):
            result = "\n".join(result.splitlines()[1:-1])
        verdict = json.loads(result)
        if type(verdict.get("correct")) is not bool or not isinstance(verdict.get("explanation"), str):
            raise ValueError("The judge returned an invalid verdict")
        self.called = True
        return json.dumps(verdict, ensure_ascii=False)


def prediction_rows(payload, scenarios, smoke):
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    recordings = {row["recording"] for row in rows}
    expected = 1 if smoke else 100
    if len(rows) != expected or len(recordings) != expected:
        raise ValueError(f"Expected {expected} distinct predictions")
    for row in rows:
        scenario = validate_recording(row["recording"], scenarios)
        if row["scenario_id"] != scenario:
            raise ValueError(f"Scenario does not match recording {row['recording']}")
        delegates = row["delegate_instructions"]
        if not isinstance(delegates, list) or not all(isinstance(item, str) for item in delegates):
            raise ValueError(f"Invalid delegate events for {row['recording']}")
    if not smoke and len({row["scenario_id"] for row in rows}) != 79:
        raise ValueError("The score requires the original 79 recorded scenarios")
    return rows


def summarize(cases):
    groups = {
        "all": cases,
        "single": [case for case in cases if case["expected_calls"] == 1],
        "multi": [case for case in cases if case["expected_calls"] > 1],
    }
    return {
        name: {
            "rows": len(group),
            "tool_selection_f1": mean(case["tool"]["score"] for case in group) if group else None,
            "argument_accuracy": mean(case["arguments"]["score"] for case in group) if group else None,
            "pass_at_1": mean(case["pass"]["passed"] for case in group) if group else None,
            "missed": sum(case["actual_calls"] == 0 for case in group),
        }
        for name, group in groups.items()
    }


def score(upstream, path, smoke):
    with result_lock(path):
        score_predictions(upstream, path, smoke)


def score_predictions(upstream, path, smoke):
    scenarios = load_gold(upstream)
    payload = (path / "predictions.jsonl").read_bytes()
    rows = prediction_rows(payload, scenarios, smoke)
    tool = load_scorer(upstream, "evaluate_tool_calls")
    passed = load_scorer(upstream, "evaluate_pass_rate")
    judge = Judge()
    client = SimpleNamespace(chat=SimpleNamespace(completions=judge))
    for module in (tool, passed):
        module._get_openai_client = lambda: client
        module.exact_match_args = disable_rule_fallback

    cases = []
    for row in rows:
        scenario = scenarios[row["scenario_id"]]
        expected_calls = scenario["expected_tool_calls"]
        actual_calls = parse_calls(row["delegate_instructions"])
        cases.append({
            "recording": row["recording"],
            "scenario_id": row["scenario_id"],
            "expected_calls": len(expected_calls),
            "actual_calls": len(actual_calls),
            "tool": tool.evaluate_tool_selection(expected_calls, actual_calls),
            "arguments": tool.evaluate_argument_accuracy(expected_calls, actual_calls, use_llm=True),
            "pass": passed.evaluate_scenario_pass(scenario, actual_calls, use_llm=True),
        })
        print(f"{len(cases)}/{len(rows)} {row['recording']}", flush=True)

    summary = summarize(cases)
    print(json.dumps(summary, indent=2))
    if smoke and not judge.called:
        raise RuntimeError("No expected tool was matched in this smoke. Try a recording that emits an expected call.")
    write_json(path / "scores.json", {
        "model": MODEL,
        "gold_sha256": GOLD_SHA256,
        "predictions_sha256": hashlib.sha256(payload).hexdigest(),
        "metrics": summary,
        "cases": cases,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    score(args.upstream, args.output_dir / ("smoke" if args.smoke else "full"), args.smoke)


if __name__ == "__main__":
    main()
