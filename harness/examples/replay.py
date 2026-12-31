"""Scripted model output for a portable Demo. Never use this vocabulary for real inference."""

import json
import re
import time


class DemoTokenizer:
    def __init__(self):
        self.tags = {
            "<unit>": 151683,
            "</unit>": 151684,
            "<|listen|>": 151705,
            "<|speak|>": 151706,
            "<|turn_eos|>": 151717,
            "<|interrupt|>": 151707,
            "<|chunk_eos|>": 151718,
            "<delegate>": 151748,
            "</delegate>": 151749,
            "<backend>": 151750,
            "</backend>": 151751,
            "<think>": 151667,
            "</think>": 151668,
            "<tool_call>": 151657,
            "</tool_call>": 151658,
            "<tool_response>": 151665,
            "</tool_response>": 151666,
        }
        self.reverse = {v: k for k, v in self.tags.items()}
        self._parts = re.compile("(" + "|".join(re.escape(t) for t in self.tags) + ")")

    def token_to_id(self, token):
        return self.tags.get(token)

    def encode(self, text, add_special_tokens=False):
        ids = []
        for part in self._parts.split(text):
            if part in self.tags:
                ids.append(self.tags[part])
            else:
                ids.extend(ord(ch) + 200000 for ch in part)
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join(
            self.reverse[x] if x in self.reverse else chr(x - 200000) for x in ids
        )


def block(name, args, *, as_string=False):
    if as_string:
        args = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
    data = json.dumps(
        {"name": name, "arguments": args}, ensure_ascii=False, separators=(",", ":")
    )
    # A string supplied on the CLI cannot add protocol boundaries. The native
    # schema validator still sees and rejects control tags after JSON decoding.
    data = data.replace("<", r"\u003c").replace(">", r"\u003e")
    return "<delegate>" + data + "</delegate>"


def encoded(tok, text):
    value = tok.encode(text, add_special_tokens=False)
    return getattr(value, "ids", value)


class Replay:
    def __init__(self, session, tok):
        self.session, self.tok = session, tok
        self.index = 0

    async def unit(self, text, *, frame=None, forced=False, pcm=None):
        feedback = await self.session.begin_unit(
            self.index, bytes(16000) if pcm is None else pcm, frame
        )
        output = await self.session.finish_unit(
            self.index, encoded(self.tok, text), forced=forced
        )
        self.index += 1
        return feedback, output

    async def turn(self, calls, *, timeout=5):
        for call in calls:
            feedback, output = await self.unit("<|speak|>" + call + "<|chunk_eos|>")
            if output.public_ids or feedback is not None:
                raise RuntimeError("unexpected public IDs or premature feedback")
        _, output = await self.unit("<|speak|><|turn_eos|><|chunk_eos|>")
        work_id = output.work_id
        if work_id is None:
            raise ValueError("replay ended without a submitted tool call")
        await self.unit("<|listen|>")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            await self.session.wait_ready(deadline - time.monotonic())
            feedback, _ = await self.unit("<|listen|>")
            if not feedback or feedback.work_id != work_id:
                raise RuntimeError("missing or misrouted result")
            if feedback.terminal:
                return feedback
        raise TimeoutError("no terminal result before the replay deadline")
