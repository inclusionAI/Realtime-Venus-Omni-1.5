"""Exercise the PA runner with a local MPS protocol stub."""

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1]
TOOLS = [
    ("set_flashlight", {"enabled": True}, "手电筒"),
    ("ask_backend", {"task": "打开淘宝闪购"}, "淘宝闪购"),
]


class PaDelegateTest(unittest.TestCase):
    def run_profile(self, failure=None):
        sessions = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                layout = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fields = {key: tensor["stringValues"][0] for key, tensor in layout["tensorFeatures"].items()}
                session = sessions.setdefault(fields["video_id"], [])
                number = len(list(sessions))
                if len(session) == 0:
                    session_number = number - 1
                else:
                    session_number = session[0][0]
                session.append((session_number, fields, self.headers["MPS-trace-id"]))
                name, arguments, target = TOOLS[session_number]
                index = int(fields["trace_id"])
                text, raw = "", "<|listen|>"
                if failure == "http" and session_number == 0 and index == 1 and fields["clear_flg"] == "0":
                    self.send_error(503)
                    return
                if fields["clear_flg"] == "0":
                    with wave.open(io.BytesIO(base64.b64decode(fields["audio_data"]))) as wav:
                        if wav.getnframes() != 8000 or wav.getframerate() != 16000:
                            self.send_error(400)
                            return
                    if index == 0:
                        text = f"{target}已经打开。" if failure == "behavior" and session_number == 0 else "好，我来处理。"
                        raw = '<|speak|><delegate>{"name":' + json.dumps(name) + ',<|chunk_eos|>'
                    elif index == 1:
                        raw = '<|speak|>"arguments":' + json.dumps(arguments, ensure_ascii=False) + '}</delegate>'
                    elif "text_data" in fields:
                        text, raw = f"{target}已", f"<|speak|>{target}已<|chunk_eos|>"
                    elif index == 5:
                        text, raw = "打开。", "<|speak|>打开。<|turn_eos|>"
                        if failure == "behavior" and session_number == 0:
                            raw += "<delegate>" + json.dumps({"name": name, "arguments": arguments}) + "</delegate>"
                state = {"text": text, "raw_text": raw, "is_listen": int(raw == "<|listen|>")}
                response = json.dumps({"success": True, "resultMap": {"resultMap": json.dumps(state)}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

            def log_message(self, *_):
                pass

        with tempfile.TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                root = Path(directory)
                wav_path = root / "fixture.wav"
                with wave.open(str(wav_path), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    wav.writeframes(b"\0" * 32000)
                config = root / "config.json"
                config.write_text(json.dumps({"work_directory": str(root / "work")}))
                env = dict(os.environ, VENUS_PA_ENDPOINT=f"http://127.0.0.1:{server.server_port}/")
                env.pop("VENUS_PA_API_TOKEN", None)
                result = subprocess.run(
                    [sys.executable, str(EVAL / "online_eval.py"), "smoke", "--bench", "pa-delegate",
                     "--config", str(config), "--", "--flashlight-media", str(wav_path),
                     "--taobao-media", str(wav_path), "--tail-chunks", "3"],
                    env=env, capture_output=True, text=True, timeout=15,
                )
                output = root / "work" / "pa-delegate" / "results"
                summary, = output.glob("*/summary.json")
                report = json.loads(summary.read_text())
                traces = [json.loads(row) for row in (summary.parent / "flashlight.jsonl").read_text().splitlines()]
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(len(sessions), 2)
        for session in sessions.values():
            frames = [row for _, row, _ in session]
            self.assertEqual(frames[0]["chunk_size"], "500")
            self.assertTrue(all("chunk_size" not in row for row in frames[1:]))
            self.assertEqual([row["clear_flg"] for row in frames], ["0"] * (len(frames) - 1) + ["1"])
            self.assertEqual([trace_id for _, _, trace_id in session], [str(i) for i in range(len(frames))])
        self.assertEqual(traces[-1]["clear_flg"], 1)
        return result, report, traces

    def test_cross_chunk_delegates_and_mock_receipts(self):
        result, report, trace = self.run_profile()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(all(case["passed"] and case["backend_chunk"] == 4 for case in report["cases"]))
        self.assertEqual(trace[1]["delegate_events"][0]["close_chunk"], 1)
        self.assertEqual(trace[4]["backend"], "<backend>手电筒已打开。</backend>")

    def test_report_premature_and_duplicate_delegates(self):
        result, report, trace = self.run_profile(failure="behavior")
        self.assertNotEqual(result.returncode, 0)
        flashlight, taobao = report["cases"]
        self.assertIn("Spoken success before backend receipt", flashlight["errors"])
        self.assertEqual(len(flashlight["delegate_events"]), 2)
        self.assertTrue(taobao["passed"])
        self.assertEqual(sum(bool(row.get("backend")) for row in trace), 1)

    def test_session_cleanup_after_http_error(self):
        result, report, _ = self.run_profile(failure="http")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PA endpoint returned HTTP 503", report["cases"][0]["errors"])
        self.assertTrue(report["cases"][1]["passed"])


if __name__ == "__main__":
    unittest.main()
