"""In-process gateway tests. No listening socket, GPU, or model files."""

import base64
import io
import tempfile
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

WEB = all(find_spec(name) for name in ("fastapi", "httpx", "av", "soundfile"))
if WEB:
    from demos.server.app import create_app
    from fastapi import WebSocketDisconnect
    from fastapi.testclient import TestClient


class CPUModel:
    def __init__(self):
        self.units = []
        self.finishes = []

    def begin(self, video, prompt, emit):
        self.emit = emit

    def think(self, samples, image, feedback):
        self.units.append((len(samples), float(samples[0])))
        return {"is_listen": not samples.any()}

    def speak(self, result, index, public):
        if not result["is_listen"]:
            self.emit({"type": "text", "utterance_id": "t", "text": "你好"})
            self.emit(
                {
                    "type": "playback",
                    "utterance_id": "t",
                    "chunk_index": index,
                    "sample_rate": 24000,
                    "data": "AQA=",
                }
            )
        return {"active": False}

    def finish(self, abort):
        self.finishes.append(abort)


@unittest.skipUnless(WEB, "requires FastAPI, httpx, PyAV and soundfile")
class GatewayTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        (root / "tmp").mkdir()
        self.model = CPUModel()
        cfg = SimpleNamespace(harness=False, trace=True, runtime=root)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.client = stack.enter_context(TestClient(create_app(cfg, self.model, pool)))

    def stop(self, ws):
        ws.send_json({"type": "stop_session"})
        with self.assertRaises(WebSocketDisconnect) as closed:
            ws.receive_json()
        self.assertEqual(closed.exception.code, 1000)

    def test_live_playback_ack_and_stats_do_not_become_inputs(self):
        pcm = base64.b64encode(b"\x00\x40" * 8000).decode()
        with self.client.websocket_connect(
            "/ws", headers={"origin": "http://testserver"}
        ) as ws:
            self.assertEqual(ws.receive_json()["type"], "ready")
            for index in range(2):
                ws.send_json(
                    {
                        "type": "audio",
                        "format": "pcm16",
                        "sample_rate": 16000,
                        "data": pcm,
                    }
                )
                self.assertEqual(ws.receive_json()["text"], "你好")
                packet = ws.receive_json()
                self.assertEqual(
                    (packet["type"], packet["chunk_index"]), ("playback", index)
                )
                ws.send_json({"type": "playback_ack", "utterance_id": "t", "chunks": 1})
                ws.send_json(
                    {"type": "playback_stats", "chunk_index": index, "gap_ms": 0}
                )
            self.stop(ws)
        self.assertEqual(self.model.units, [(8000, 0.5)] * 2)

    def test_busy_until_disconnect_then_reusable(self):
        with self.client.websocket_connect("/ws") as owner:
            first = owner.receive_json()
            self.assertTrue(self.client.get("/health").json()["busy"])
            with self.client.websocket_connect("/ws") as other:
                self.assertEqual(
                    other.receive_json(), {"type": "fatal_error", "code": "busy"}
                )
                with self.assertRaises(WebSocketDisconnect) as busy:
                    other.receive_json()
                self.assertEqual(busy.exception.code, 1013)
            owner.close()
            with self.assertRaises(WebSocketDisconnect):
                owner.receive_json()
        self.assertEqual(self.model.finishes, [True])
        self.assertFalse(self.client.get("/health").json()["busy"])
        with self.client.websocket_connect("/ws") as ws:
            self.assertNotEqual(ws.receive_json()["session_id"], first["session_id"])
            self.stop(ws)

    def test_cross_origin_websocket_denied_before_claim(self):
        with (
            self.assertRaises(WebSocketDisconnect) as refused,
            self.client.websocket_connect(
                "/ws", headers={"origin": "https://outside.invalid"}
            ),
        ):
            self.fail("unexpected WebSocket acceptance")
        self.assertEqual(refused.exception.code, 1008)
        self.assertFalse(self.client.get("/health").json()["busy"])

    def test_upload_requires_session_token_and_is_single_use(self):
        with self.client.websocket_connect("/ws?mode=file&source=audio_file") as ws:
            ready = ws.receive_json()
            path = f"/api/sessions/{ready['session_id']}/audio"
            token = {"X-Venus-Session-Token": ready["upload_token"]}
            for headers in (
                {},
                {"X-Venus-Session-Token": "wrong"},
                {**token, "origin": "https://outside.invalid"},
            ):
                self.assertEqual(
                    self.client.post(path, headers=headers).status_code, 403
                )
            raw = io.BytesIO()
            with wave.open(raw, "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(b"\x00\x00" * 200)
            response = self.client.post(path, headers=token, content=raw.getvalue())
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(self.client.post(path, headers=token).status_code, 409)
            self.assertEqual(ws.receive_json()["state"], "feeding")
            self.assertEqual(ws.receive_json()["state"], "complete")
            self.assertEqual(self.model.finishes, [False])
            self.stop(ws)
        self.assertEqual(self.client.post(path, headers=token).status_code, 403)
