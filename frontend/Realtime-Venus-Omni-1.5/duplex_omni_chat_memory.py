"""Compare equal-window FIFO and two-tier memory on a 90 s Omni replay.

Run without arguments for four questions at 84 s. The color and landmark
videos contain spoken questions. Both boat clips receive the same text
question. Use --westlake for the two boat counts alone. Each comparison
runs 30 s FIFO and 15 + 15 s memory in separate sessions.
Use --memory-seconds 12 to try a shorter window.
A supplied video uses the checkpoint window and replays only memory
unless you add --compare. Custom videos never receive the demo question.
For example, use video.mp4 --compare --text "What did you see first?"
--text-at 168 to ask at 84 s. Each step is 500 ms. The two replays use
separate KV caches. See comparison.json for both responses and each
case directory for the memory run and the FIFO baseline in fifo/.
"""
from copy import copy
from functools import partial
from importlib import import_module
from inspect import signature
import json
from unicodedata import east_asian_width

from infer import HERE, build_argparser, prepare_speaker, replay_loop


QUESTION_CHUNK = 168  # Spoken questions start at 84 s in the bundled files.


def _fifo_prepare(prepare, memory_type, window_options):
    # Reuse the checkpoint's pre-RoPE key capture and compaction. Evict entire
    # chunks before prefill, including old text. Never promote any KV to L1/L2.
    if not hasattr(memory_type, "_retire"):
        raise RuntimeError("FIFO comparison needs a checkpoint with prefill-time memory eviction.")

    class FIFO(memory_type):
        def __init__(self, duplex):
            super().__init__(duplex, **window_options)
            self.RECENT = self.WINDOW

        def _retire(self):
            first = self.completed + 1 - self.WINDOW
            # Every layer keeps the same rows because we never rank media.
            rows = (self.unit[0] >= first).nonzero(as_tuple=True)[0]
            self._compact(rows.expand(self.layers, -1))
            history = self.decoder._unit_history
            del history[:max(0, len(history) + 1 - self.WINDOW)]

    def start(**kwargs):
        session = prepare(**kwargs)
        session.memory = FIFO(session.engine.duplex)
        return session
    return start


def _replay(args, model, outdir, spk_tokens, options, *, fifo=False):
    if fifo:
        package = type(model).__module__.rpartition(".")[0]
        memory_type = import_module(package + ".duplex_memory").DuplexMemory
        window = {k: v for k, v in options.items() if k == "memory_seconds"}
        model.prepare = _fifo_prepare(model.prepare, memory_type, window)
    else:
        model.prepare = partial(model.prepare, **options)
    try:
        result, _, _ = replay_loop(args, "omni", model, outdir, spk_tokens)
        session = model.session
        stats = session.memory.stats()
        if fifo and any(stats[k] for k in ("visual_l1", "visual_l2", "audio_l1", "audio_l2")):
            raise RuntimeError("FIFO retained historical media. Cannot compare these runs.")
        if stats["chunks"] != result["chunks"]:
            raise RuntimeError("Memory did not process every replay chunk.")
        (outdir / "memory.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        if not args.skip_talker:
            (outdir / "speech_trace.json").write_text(
                json.dumps(session.talker.trace), encoding="utf-8"
            )
        print("[fifo]" if fifo else "[memory]", stats)
        print("[out]", outdir)
        return result, session.memory.WINDOW
    finally:
        del model.prepare
        model.reset_session()


def _answer(outdir, start):
    with (outdir / "chunks.jsonl").open(encoding="utf-8") as f:
        chunks = (json.loads(line) for line in f)
        return "".join(c["text"] for c in chunks if c["chunk"] >= start).strip()


def _compare(args, model, outdir, spk_tokens, options, *, reference=None, spoken_question=None):
    print("[1/2] Two-tier memory", flush=True)
    result, window = _replay(args, model, outdir, spk_tokens, options)
    print("[2/2] FIFO", flush=True)
    baseline, fifo_window = _replay(args, model, outdir / "fifo", spk_tokens, options, fifo=True)
    if window != fifo_window or result["chunks"] != baseline["chunks"]:
        raise RuntimeError("The replay lengths or window sizes differ.")
    # The spoken transcript is display metadata only. Both runs use the MP4 audio.
    question = spoken_question or args.text
    start = QUESTION_CHUNK if spoken_question else (args.text_at if args.text else 0)
    seconds = window / 2
    summary = dict(window_seconds=seconds, structure_chunks=window, seed=args.seed,
                   question=question, question_seconds=start / 2 if question else None,
                   fifo=_answer(outdir / "fifo", start), memory=_answer(outdir, start))
    if question:
        summary["question_type"] = "speech" if spoken_question else "text"
    # Reference labels are only displayed after both replays finish.
    if reference is not None:
        summary["reference"] = reference
    (outdir / "comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nRecall comparison  |  {window} chunks × 500 ms  |  seed {args.seed}")
    if question:
        print(f"Question ({summary['question_type']}) at {start / 2:g} s  {question}")
    print("-" * 60)
    if reference is not None:
        print(f"{'Reference':<32}  {reference}")
    for key, label in (("fifo", f"Without memory · FIFO {seconds:g} s"),
                       ("memory", f"With memory · {seconds/2:g} s + {seconds/2:g} s")):
        print(f"{label:<32}  {summary[key] or '(no speech)'}")
    print("-" * 60)
    print("[comparison]", outdir / "comparison.json")
    return result, summary


def _examples(args, model, outdir, spk_tokens, options):
    count = "视频刚开始的时候，你看到了几艘木船？简短回答就好。"
    cases = [
        ("color", "color90_speech.mp4", "speech", "视频开头的纯色屏幕是什么颜色？", "红色"),
        ("boats_a", "westlake90.mp4", "text", count, "两艘"),
        ("boats_b", "oneboat90.mp4", "text", count, "一艘"),
        ("landmark", "landmark90_speech.mp4", "speech",
         "刚离开码头时，从两艘木船之间的空隙看过去，岸上正中间立着一座什么建筑？", "牌坊"),
    ]
    if args.westlake:
        cases = [case for case in cases if case[0] in ("boats_a", "boats_b")]

    rows = []
    for index, (name, video, kind, question, reference) in enumerate(cases, 1):
        print(f"\n[{index}/{len(cases)}] {name} · {kind} · {question}", flush=True)
        run = copy(args)
        run.input = HERE / "cases" / video
        run.text = question if kind == "text" else None
        _, summary = _compare(
            run, model, outdir / name, spk_tokens, options, reference=reference,
            spoken_question=question if kind == "speech" else None,
        )
        rows.append(dict(case=name, **summary))

    path = outdir / "comparison.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def cell(text, width):
        text = " ".join(text.split()) or "(no speech)"
        columns = sum(2 if east_asian_width(c) in "WF" else 1 for c in text)
        return text + " " * max(1, width - columns)

    seconds = rows[0]["window_seconds"]
    print(f"\nRecall  |  FIFO {seconds:g} s  |  "
          f"Memory {seconds / 2:g} + {seconds / 2:g} s")
    print(cell("Case", 14) + cell("Reference", 14) + cell("Without memory", 24) + "With memory")
    print("-" * 68)
    for row in rows:
        print(cell(row["case"], 14) + cell(row["reference"], 14)
              + cell(row["fifo"], 24) + (row["memory"] or "(no speech)"))
    print("[comparison]", path)
    return rows


def main(argv=None):
    parser = build_argparser()
    parser.description = __doc__
    parser.set_defaults(mode="omni", text_at=None,
                        out_tag="venus_omni_memory", tokens_per_chunk=[12])
    parser.add_argument(
        "--memory-seconds", type=int, metavar="N",
        help="Window in whole seconds (30 for the built-in examples, checkpoint default for "
             "custom input). Keep all structural chunks "
             "and split media capacity equally between recent input and older memory.",
    )
    parser.add_argument("--compare", action="store_true",
                        help="Also run FIFO on a supplied video using the same total window.")
    parser.add_argument("--westlake", action="store_true",
                        help="Run just the two West Lake boat-count comparisons.")
    args = parser.parse_args(argv)
    if args.westlake and (args.input is not None or args.text is not None):
        parser.error("--westlake supplies both clips and the question.")
    if args.text_at is None:
        args.text_at = QUESTION_CHUNK if args.input is None else 6
    if args.input is None and args.text is None and args.memory_seconds is None:
        args.memory_seconds = 30
    if args.memory_seconds is not None and args.memory_seconds < 1:
        parser.error("--memory-seconds must be a positive whole number of seconds")
    if args.mode != "omni" or args.receipt is not None:
        parser.error("This example only accepts Omni video input.")
    if args.first_chunk_budget == -1:
        args.first_chunk_budget = None
    args.model = args.model.resolve()
    outdir = args.out or HERE / "results_wavs" / args.out_tag

    import torch
    from transformers import AutoModel

    torch.manual_seed(args.seed)
    model = AutoModel.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16,
        skip_talker=args.skip_talker, attn_implementation=args.attention,
    ).eval().to(args.device)
    parameters = signature(model.prepare).parameters
    if "use_memory" not in parameters:
        parser.error("Use a checkpoint with support for prepare(use_memory=True).")

    options = {"use_memory": True}
    if args.memory_seconds is not None:
        if "memory_seconds" in parameters:
            options["memory_seconds"] = args.memory_seconds
        elif args.memory_seconds != 12:
            parser.error("This checkpoint only supports 12 seconds. Use a checkpoint with "
                         "prepare(memory_seconds=...) for a different window.")

    spk_tokens = prepare_speaker(args, model)

    if args.input is None:
        if args.text is None:
            return _examples(args, model, outdir, spk_tokens, options)
        # A custom text question uses the silent copy of the opening card video.
        args.input = HERE / "cases" / "color90.mp4"
        return _compare(args, model, outdir, spk_tokens, options)[0]
    if args.compare:
        return _compare(args, model, outdir, spk_tokens, options)[0]
    result, _ = _replay(args, model, outdir, spk_tokens, options)
    return result


if __name__ == "__main__":
    main()
