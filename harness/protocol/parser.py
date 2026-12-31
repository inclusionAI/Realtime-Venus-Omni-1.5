"""Token-level boundary for a 500 ms turn. Never scan user or backend text for calls."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index

from harness.tools.registry import safe_text

OPEN = "<delegate>"
CLOSE = "</delegate>"
TURN = "<|turn_eos|>"
INTERRUPT = "<|interrupt|>"
LISTEN = "<|listen|>"
BOUNDARIES = ("<unit>", "</unit>", "<|speak|>", "<|chunk_eos|>")
PRIVATE = ("backend", "think", "tool_call", "tool_response")


@dataclass(frozen=True)
class Unit:
    public_ids: tuple[int, ...]
    opened: bool
    blocks: tuple[str | None, ...]
    ended: bool
    aborted: bool
    listening: bool
    offsets: tuple[int, ...]


class NativeProtocol:
    """One instance per session. Decode only explicitly closed private token spans."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        lookup = (
            getattr(tokenizer, "token_to_id", None) or tokenizer.convert_tokens_to_ids
        )
        required = (
            OPEN,
            CLOSE,
            TURN,
            INTERRUPT,
            LISTEN,
            *BOUNDARIES,
            "<backend>",
            "</backend>",
        )
        ids = {t: lookup(t) for t in required}
        if len(set(ids.values())) != len(ids) or any(
            type(v) is not int or v < 0 or v == getattr(tokenizer, "unk_token_id", None)
            for v in ids.values()
        ):
            raise ValueError("missing or non-unique 500 ms protocol token")
        self.ids = ids
        self.boundaries = {ids[t] for t in BOUNDARIES}
        for key in ("<|chunk_tts_eos|>", "<|chunk_bos|>"):
            value = lookup(key)
            if value is not None and value != getattr(tokenizer, "unk_token_id", None):
                self.boundaries.add(value)
        self.hidden = {
            lookup(f"<{n}>"): lookup(f"</{n}>")
            for n in PRIVATE
            if lookup(f"<{n}>") is not None
            and lookup(f"</{n}>") is not None
            and lookup(f"<{n}>") != lookup(f"</{n}>")
        }
        added = getattr(tokenizer, "get_added_tokens_decoder", dict)() or getattr(
            tokenizer, "added_tokens_decoder", {}
        )
        self.controls = (
            set(ids.values())
            | set(self.hidden)
            | set(self.hidden.values())
            | set(getattr(tokenizer, "all_special_ids", ()))
            | self.boundaries
            | {
                k
                for k, v in added.items()
                if getattr(v, "special", False) or str(v).startswith("<")
            }
        )
        self._total = self._start = 0
        self._stack = []
        self._body = None
        self._invalid = False
        self._discard = False
        self._units = 0
        self._in_turn = False

    @property
    def busy(self):
        return bool(
            self._body is not None or self._stack or self._discard or self._in_turn
        )

    def _reset(self):
        self._body = None
        self._stack.clear()
        self._in_turn = self._invalid = self._discard = False
        self._units = 0

    def read(self, generated_ids, *, forced=False) -> Unit:
        """Read a contiguous model output unit, before removing private IDs for TTS."""
        tokens = tuple(index(x) for x in generated_ids)
        ids = self.ids
        if not tokens or any(t < 0 for t in tokens):
            raise ValueError("expected a non-empty unit of valid token IDs")
        public, blocks, offsets = [], [], []
        base = self._total
        self._total += len(tokens)
        opened = ended = aborted = False
        listening = tokens[0] == ids[LISTEN]
        if self._in_turn:
            self._units += 1
        if self._units >= 32:
            self._discard = True
            aborted = True
        for i, token in enumerate(tokens):
            if token in (ids[TURN], ids[INTERRUPT], ids[LISTEN]):
                ended = token == ids[TURN]
                aborted |= (
                    token == ids[INTERRUPT]
                    or self._discard
                    or (token == ids[LISTEN] and self._in_turn)
                )
                if self._body is not None and not aborted:
                    blocks.append(None)
                    offsets.append(self._start)
                self._reset()
                # Never accept a second turn hidden behind a state transition.
                break
            if self._discard:
                continue
            if token in self.boundaries:
                # Only span continuations at a unit edge are transparent. A special
                # token embedded inside JSON cannot be stripped to make it valid.
                if self._body is not None and i not in (0, len(tokens) - 1):
                    self._invalid = True
                continue
            if self._stack:
                if token == self._stack[-1]:
                    self._stack.pop()
                elif token in self.hidden:
                    if len(self._stack) >= 8:
                        self._discard = True
                    else:
                        self._stack.append(self.hidden[token])
                continue
            if token == ids[OPEN]:
                if self._body is not None:
                    self._discard = True
                    aborted = True
                    continue
                self._start = base + i
                self._body = []
                self._invalid = False
                opened = self._in_turn = True
            elif token == ids[CLOSE]:
                if self._body is not None:
                    payload = None
                    if self._body and not self._invalid:
                        payload = self.tok.decode(self._body, skip_special_tokens=False)
                    blocks.append(payload)
                    offsets.append(self._start)
                    self._body = None
            elif token in self.hidden:
                if self._body is not None:
                    self._invalid = True
                self._stack.append(self.hidden[token])
            elif self._body is not None:
                if token in self.controls or len(self._body) >= 1024:
                    self._invalid = True
                elif not self._invalid:
                    self._body.append(token)
            elif token not in self.controls:
                public.append(token)
        if forced and (self._in_turn or opened or blocks):
            # A decoder length stop is not a genuine delimiter.
            aborted = True
            self._reset()
            self._discard = not (ended or listening)
        return Unit(
            tuple(public),
            opened,
            tuple(blocks) if not aborted else (),
            ended,
            aborted,
            listening,
            tuple(offsets) if not aborted else (),
        )

    def encode_feedback(self, value: str):
        clean = safe_text(value)
        if not clean:
            raise ValueError("empty backend feedback")
        text = f"<backend>{clean}</backend>"
        encoded = self.tok.encode(text, add_special_tokens=False)
        tokens = tuple(getattr(encoded, "ids", encoded))
        if (
            len(tokens) < 3
            or tokens[0] != self.ids["<backend>"]
            or tokens[-1] != self.ids["</backend>"]
            or any(t in self.controls for t in tokens[1:-1])
        ):
            raise ValueError("unsafe feedback encoding")
        return text, tokens
