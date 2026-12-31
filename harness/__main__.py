"""Command-line interface for the Realtime-Venus Harness."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys


def _parser():
    from .examples.demo import cases, daily_cases

    parser = argparse.ArgumentParser(
        prog="venus-harness",
        description="Run a Realtime-Venus Harness example. Defaults to demo.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, description, *, tokenizer=True, daily=False):
        sub = commands.add_parser(name, help=description)
        if tokenizer:
            sub.add_argument("--tokenizer", help="Optional path to a compatible tokenizer.json")
        if daily:
            sub.add_argument("--language", choices=("zh", "en"), default="zh")
            sub.add_argument(
                "--data",
                default=os.getenv("VENUS_HARNESS_DATA") or None,
                help="Use a local snapshot instead of the network",
            )
        return sub

    for name, items, description in (
        ("demo", daily_cases(), "Replay two scripted calls using real public data"),
        ("office", cases(), "Try offline tool calls and an example ask_backend Skill"),
    ):
        sub = command(name, description, daily=name == "demo")
        sub.add_argument("--case", choices=tuple(items))
        sub.add_argument(
            "--prompt", action="store_true", help="Also print the active tool prompt"
        )
        sub.add_argument(
            "--ids", action="store_true", help="Show feedback boundary IDs"
        )
        if name == "office":
            sub.add_argument(
                "--config", help="Use a configured backend for the office examples"
            )

    call = command("call", "Call a daily tool with JSON arguments", daily=True)
    call.add_argument("name", help="get_exchange_rate or check_workday")
    call.add_argument("arguments", nargs="?", default="{}", help="A JSON object")
    command(
        "prompt",
        "Show the model system prompt and registered tools",
        daily=True,
        tokenizer=False,
    )
    command("recorded", "Replay an offline recording of two Omni calls")
    prepare = command(
        "prepare", "Download a fresh snapshot for an offline machine", tokenizer=False
    )
    prepare.add_argument("file", help="Name of a new JSON file")
    return parser


async def _run(args, parser):
    from harness.tools.daily.queries import daily_tools
    from harness.tools.daily.source import DailyData, NoData

    tok = None
    if getattr(args, "tokenizer", None):
        try:
            from tokenizers import Tokenizer
        except ImportError:
            parser.error(
                "install the optional tokenizer dependency with pip install './harness[tokenizer]'"
            )
        try:
            tok = Tokenizer.from_file(args.tokenizer)
        except Exception:  # noqa: BLE001 - tokenizers raises plain Exception for invalid JSON
            parser.error("could not load the selected tokenizer.json")
    if args.command == "prepare":
        try:
            published, years = await DailyData().export(args.file)
        except FileExistsError:
            parser.error("file already exists, choose a new filename")
        except (NoData, OSError, ValueError) as exc:
            print(
                f"Could not prepare public data ({exc}). Check network access and the output path.",
                file=sys.stderr,
            )
            return 1
        print(f"{args.file} · ECB {published} · holiday-cn {', '.join(years)}")
        return 0
    if args.command == "recorded":
        from .examples.recorded import replay

        await replay(tok)
        return 0
    if args.command in ("call", "prompt"):
        from .examples.call import run

        return await run(
            daily_tools(language=args.language, data_file=args.data),
            getattr(args, "name", None),
            getattr(args, "arguments", "{}"),
            tokenizer=tok,
            language=args.language,
        )
    from .examples.demo import run

    rc = await run(
        office=args.command == "office",
        case=args.case,
        tokenizer=tok,
        config=getattr(args, "config", None),
        prompt=args.prompt,
        ids=args.ids,
        language=getattr(args, "language", "zh"),
        data_file=getattr(args, "data", None),
    )
    if rc and args.command == "demo":
        print("Offline demo: python -m harness recorded", file=sys.stderr)
    return rc


def main(argv=None):
    parser = _parser()
    args = parser.parse_args((sys.argv[1:] if argv is None else argv) or ["demo"])
    return asyncio.run(_run(args, parser))


if __name__ == "__main__":
    raise SystemExit(main())
