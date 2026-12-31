"""Loopback GPU service. Only a trusted local web host (possibly via SSH) connects."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import struct
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import numpy as np
from PIL import Image
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

LOG = logging.getLogger(__name__)


def unpack(packet):
    """One command per unit. Avoid another round trip for the feedback channel."""
    if not isinstance(packet, bytes) or len(packet) < 32004:
        raise ValueError("Expected one audio unit")
    size = struct.unpack_from("!I", packet)[0]
    if size > 65536 or len(packet) < size + 32004:
        raise ValueError("Malformed unit")
    header = json.loads(packet[4:4+size])
    wave = np.frombuffer(packet, "<f4", 8000, offset=4+size).copy()
    if not np.isfinite(wave).all():
        raise ValueError("Invalid audio")
    jpeg = packet[32004+size:]
    image = None
    if jpeg:
        with Image.open(io.BytesIO(jpeg), formats=["JPEG"]) as src:
            if src.width * src.height > 12_000_000:
                raise ValueError("Invalid image")
            image = src.convert("RGB")
    return header, wave, image


def worker(runtime, pool):
    lock = Lock()
    tokenizer = runtime.tokenizer_path.read_bytes()
    digest = hashlib.sha256(tokenizer).hexdigest()

    def handle(ws):
        def send(**event):
            ws.send(json.dumps(event, ensure_ascii=False, allow_nan=False))

        def run(fn, *args):
            return pool.submit(fn, *args).result()

        def emit(event):
            send(type="event", event=event)

        if ws.request.path != "/inference":
            ws.close(1008)
            return
        try:
            first = json.loads(ws.recv(timeout=15))
            if first["type"] == "info":
                send(type="info", protocol=1, tokenizer=digest, busy=lock.locked())
                if first.get("fetch"):
                    ws.send(tokenizer)
                return
            if first["type"] != "begin" or first.get("tokenizer") != digest:
                ws.close(1008, "Model changed. Reconnect the local host.")
                return
            if not lock.acquire(False):
                send(type="busy")
                return
            try:
                run(runtime.begin, first["video"], first["prompt"], emit)
                send(type="ready", prompt=runtime.digest)
                index = 0
                while True:
                    packet = ws.recv(timeout=180)
                    if packet in ("finish", "abort"):
                        run(runtime.finish, packet == "abort")
                        send(type="end")
                        return
                    meta, wave, image = unpack(packet)
                    if meta["index"] != index:
                        raise ValueError("Out-of-order input")
                    result = run(runtime.think, wave, image, meta["feedback"], meta["reply_to"])
                    chunk = result["native"]
                    details = run(runtime.speak, result, index, None)
                    send(type="unit", index=index, listen=bool(result.get("is_listen")),
                         ids=[int(i) for i in chunk.token_ids],
                         calls=[c["request_id"] for c in chunk.calls], details=details)
                    index += 1
            finally:
                try:
                    run(runtime.finish, True)
                finally:
                    lock.release()
        except ConnectionClosed:
            pass
        except Exception as exc:
            LOG.error("Inference connection ended (%s)", type(exc).__name__)
            ws.close(1011, "Inference failed")
    return handle


def serve_model(port):
    from .runtime import Runtime

    with ThreadPoolExecutor(1, thread_name_prefix="venus") as pool:
        model = pool.submit(Runtime).result()
        with serve(worker(model, pool), "127.0.0.1", port, origins=[None],
                   max_size=2**21, compression=None, close_timeout=3) as server:
            print(f"GPU ready at ws://127.0.0.1:{port}/inference", flush=True)
            server.serve_forever()
