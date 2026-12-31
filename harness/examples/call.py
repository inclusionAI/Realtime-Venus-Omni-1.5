"""Exercise one trusted local Trace registration through the complete native path."""

from __future__ import annotations

import argparse
import asyncio

from harness import Traces, open_omni
from harness.tools.catalog import register_module

from .replay import DemoTokenizer, Replay, block


async def run(traces, name=None, arguments="{}", *, tokenizer=None, language="zh"):
    """No provider path, credentials or routing table is required for a direct API."""
    tok = tokenizer or DemoTokenizer()
    async with open_omni(traces, tok, language=language) as session:
        if not name:
            print(session.system_prompt)
            return 0
        # Preserve the original argument string, including duplicate keys. The native
        # schema validator is the only place that decides whether to dispatch it.
        private = block(name, arguments)
        replay = Replay(session, tok)
        spec = session.registry.tools.get(name)
        result = await replay.turn(
            [private], timeout=(spec.timeout_s if spec else 0) + 5
        )
        work = session.work(result.work_id)
        call = work["tool_calls"][0]
        print(f"{name} · {call['status']} · {call['latency_ms']} ms")
        print(result.text)
        return 0 if work["outcome"] == "completed" else 1


def main():
    parser = argparse.ArgumentParser(
        description="Replay traces from a local module with the Realtime-Venus Harness."
    )
    parser.add_argument(
        "module",
        help="Trusted module or .py file exporting register(traces) or a traces collection",
    )
    parser.add_argument("name", nargs="?", help="Omit to print the active tool prompt")
    parser.add_argument("arguments", nargs="?", default="{}", help="One JSON object")
    parser.add_argument(
        "--tokenizer", help="Path to the tokenizer.json used for protocol replay"
    )
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    args = parser.parse_args()
    # Only a trusted operator selects imports. Model output cannot name a module.
    try:
        traces = register_module(Traces(), args.module, allow_legacy=True)
    except (ValueError, ImportError, OSError) as exc:
        parser.error(str(exc))
    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(args.tokenizer)
    return asyncio.run(
        run(traces, args.name, args.arguments, tokenizer=tok, language=args.language)
    )


if __name__ == "__main__":
    raise SystemExit(main())
