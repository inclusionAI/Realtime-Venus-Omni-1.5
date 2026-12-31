"""Replay two recorded tool calls and execute the tools locally."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from harness.protocol import open_omni

from .office import traces
from .replay import DemoTokenizer, encoded


async def replay(tokenizer=None):
    sample = json.loads(
        Path(__file__).with_name("recorded_tool_calls.json").read_text(encoding="utf-8")
    )
    tok = tokenizer or DemoTokenizer()
    print("回放已录制的模型输出，并在本地执行工具调用。")
    print("原始 ID 回放" if tokenizer else "按原始 500 ms 边界回放解码文本")
    print("问题", sample["utterance"])
    work_ids = []
    results = []
    async with open_omni(traces, tok) as session:
        for i, unit in enumerate(sample["units"]):
            # The test clock only waits at the recorded injection point. Live sessions
            # keep sampling instead. No audio or microphone access is needed here.
            if i == len(sample["units"]) - 1:
                await session.wait_ready()
            result = await session.begin_unit(i, bytes(16000))
            if result:
                results.append(result)
                print(f"单元 {i:02d} · 回传", result.text)
            if "<delegate>" in unit["decoded"]:
                print(
                    f"单元 {i:02d} · 调用",
                    unit["decoded"]
                    .removeprefix("<|speak|>")
                    .removesuffix("<|chunk_eos|>"),
                )
            ids = unit["generated_ids"] if tokenizer else encoded(tok, unit["decoded"])
            if (
                tokenizer
                and tok.decode(ids, skip_special_tokens=False) != unit["decoded"]
            ):
                raise ValueError(f"tokenizer output differs from the recording at unit {i}")
            out = await session.finish_unit(i, ids)
            if out.work_ids:
                work_ids.extend(out.work_ids)
                print(f"单元 {i:02d} · turn_eos，提交 {len(out.work_ids)} 个 Work")
        if len(results) != 1 or [results[0].work_id] != work_ids:
            raise AssertionError(
                "the trace must produce a single Work and a single result"
            )
        result = results[0]
        records = session.work(result.work_id)["tool_calls"]
        if len(records) != 2 or not all(c["status"] == "ok" for c in records):
            raise AssertionError("one or more calls were lost")
        if result.text != sample["feedback"] or (
            tokenizer and list(result.token_ids) != sample["feedback_ids"]
        ):
            raise AssertionError("tool feedback differs from the recorded result")
        print("原始模型后续回答（录制）", sample["public_reply"])
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--tokenizer", help="Use the tokenizer.json from the recording to replay the original token IDs"
    )
    args = cli.parse_args()
    tokenizer = None
    if args.tokenizer:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(args.tokenizer)
    asyncio.run(replay(tokenizer))
