"""The local host relays media, not local paths or agent credentials, to the GPU."""
import hashlib
import json
import struct
from types import SimpleNamespace

from tokenizers import Tokenizer
from websockets.sync.client import connect


class RemoteRuntime:
    accepts_jpeg = True

    def __init__(self, port):
        self.url = f"ws://127.0.0.1:{port}/inference"
        self.ws = None
        self.digest = None
        self._held = None
        with self._connect() as ws:
            ws.send('{"type":"info","fetch":true}')
            info = json.loads(ws.recv(timeout=10))
            data = ws.recv(timeout=60)
        self.hash = hashlib.sha256(data).hexdigest()
        if info.get("protocol") != 1 or self.hash != info.get("tokenizer"):
            raise RuntimeError("Incompatible Realtime-Venus-Omni-1.5 worker")
        self.tokenizer = Tokenizer.from_str(data.decode("utf8"))

    def _connect(self, *, close_timeout=2):
        return connect(self.url, proxy=None, open_timeout=8, close_timeout=close_timeout,
                       compression=None, max_size=16 * 1024**2)

    def probe(self):
        # An SSH forward may delay TCP teardown even after a valid status reply.
        # Keep that delay out of the health-check budget.
        with self._connect(close_timeout=0.2) as ws:
            ws.send('{"type":"info"}')
            info = json.loads(ws.recv(timeout=4))
        return info["tokenizer"] == self.hash, info["busy"]

    def begin(self, video, prompt, emit):
        self.ws = self._connect()
        self.emit = emit
        self.index = 0
        self.digest = hashlib.sha256(prompt.encode()).hexdigest()
        self.ws.send(json.dumps(dict(type="begin", video=video, prompt=prompt, tokenizer=self.hash)))
        if self._read("ready").get("prompt") != self.digest:
            raise RuntimeError("Model did not bind this session's prompt")

    def _read(self, kind):
        while True:
            item = json.loads(self.ws.recv(timeout=45))
            if item["type"] == kind:
                return item
            if item["type"] != "event":
                raise RuntimeError("Unexpected inference reply")
            event = item["event"]
            if event["type"] not in {"tool_call", "text", "playback", "playback_end", "playback_abort", "response_end"}:
                raise RuntimeError("Invalid model event")
            if self._held is not None:
                self._held.append(event)
            else:
                self.emit(event)

    def think(self, wave, jpeg, feedback, reply_to=None):
        meta = json.dumps(dict(index=self.index, feedback=feedback, reply_to=reply_to),
                          ensure_ascii=False).encode()
        self.ws.send(struct.pack("!I", len(meta)) + meta + wave.astype("<f4", copy=False).tobytes() + (jpeg or b""))
        # Deliver the receipt before its first spoken caption, as in single-host mode.
        self._held = [] if feedback else None
        data = self._read("unit")
        if data["index"] != self.index:
            raise RuntimeError("Lost unit synchronization")
        self.index += 1
        native = SimpleNamespace(token_ids=data["ids"], calls=[{"request_id": k} for k in data["calls"]])
        return dict(is_listen=data["listen"], native=native, details=data["details"])

    def speak(self, result, index, public):
        # The merged worker already streamed the model's own filtered public audio.
        for event in self._held or ():
            self.emit(event)
        self._held = None
        return result["details"]

    def finish(self, abort):
        if self.ws is None:
            return
        try:
            if not abort:
                self.ws.send("finish")
                self._read("end")
        finally:
            self.ws.close()
            self.ws = self.emit = self._held = None
