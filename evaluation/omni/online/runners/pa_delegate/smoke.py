"""Replay two PA Delegate scenarios against a deployed 500 ms Duplex endpoint."""

import argparse
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from itertools import chain, repeat
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

UNIT_BYTES = 16_000  # 500 ms of 16 kHz mono PCM16
CONTROLS = re.compile(r"<\|(?:speak|listen|chunk_eos|turn_eos|interrupt)\|>|</?unit>")
DELEGATE = re.compile(r"<delegate>(.*?)</delegate>", re.DOTALL)
CASES = {
    "flashlight": ("手电筒", "set_flashlight", {"enabled": True}),
    "taobao": ("淘宝闪购", "ask_backend", {"task": "打开淘宝闪购"}),
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def media_chunks(path):
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as source:
                if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 16000):
                    raise RuntimeError("WAV input must be 16 kHz mono PCM16")
                pcm = source.readframes(source.getnframes())
        except (wave.Error, EOFError):
            raise RuntimeError("Invalid PCM WAV input") from None
        images = []
    else:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is required for video input")
        command = [ffmpeg, "-nostdin", "-v", "error", "-i", str(path)]
        with tempfile.TemporaryDirectory() as directory:
            try:
                pcm = subprocess.check_output(
                    command + ["-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
                    stderr=subprocess.PIPE,
                )
                subprocess.run(
                    command + ["-map", "0:v:0", "-vf", "fps=2:start_time=0", str(Path(directory) / "%08d.jpg")],
                    capture_output=True, check=True,
                )
            except subprocess.CalledProcessError:
                raise RuntimeError("Could not decode both audio and video from the input clip") from None
            images = [p.read_bytes() for p in sorted(Path(directory).glob("*.jpg"))]
            if not images:
                raise RuntimeError("Video has no frames on the 500 ms grid")
    if not pcm:
        raise RuntimeError("Input has no audio")
    chunks = []
    count = (len(pcm) + UNIT_BYTES - 1) // UNIT_BYTES
    for index in range(max(count, len(images))):
        unit = pcm[index * UNIT_BYTES:(index + 1) * UNIT_BYTES].ljust(UNIT_BYTES, b"\0")
        wav = io.BytesIO()
        with wave.open(wav, "wb") as output:
            output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            output.writeframes(unit)
        image = images[min(index, len(images) - 1)] if images else b""
        chunks.append((base64.b64encode(wav.getvalue()).decode(), base64.b64encode(image).decode()))
    return chunks


def parse_result(payload):
    if isinstance(payload, list) and len(payload) == 3 and payload[0] == 0:
        payload = payload[2]
    if not isinstance(payload, dict) or payload.get("success") is False:
        raise RuntimeError("PA endpoint reported an inference error")
    result = payload.get("resultMap", payload)
    if isinstance(result, dict):
        result = result.get("resultMap", result)
    if isinstance(result, str):
        result = json.loads(result)
    if not isinstance(result, dict) or "is_listen" not in result:
        raise RuntimeError("PA endpoint returned no Duplex state")
    return result


def send(opener, args, video_id, index, **fields):
    trace_id = str(index)
    values = {"video_id": video_id, "trace_id": trace_id, "clear_flg": "0", **fields}
    payload = {"features": {}, "tensorFeatures": {
        name: {"shapes": [1], "stringValues": [value]} for name, value in values.items()
    }}
    headers = {"Content-Type": "application/json;charset=utf-8", "MPS-http-version": "1.0",
               "MPS-trace-id": trace_id}
    if args.app_name:
        headers["MPS-app-name"] = args.app_name
    token = os.environ.get("VENUS_PA_API_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(args.endpoint, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with opener.open(request, timeout=args.timeout) as response:
            body = response.read((8 << 20) + 1)
    except HTTPError as error:
        error.close()
        raise RuntimeError(f"PA endpoint returned HTTP {error.code}") from None
    except OSError:
        raise RuntimeError("PA endpoint connection failed or timed out") from None
    if len(body) > 8 << 20:
        raise RuntimeError("PA endpoint response exceeded 8 MiB")
    try:
        return parse_result(json.loads(body))
    except (ValueError, UnicodeError):
        raise RuntimeError("PA endpoint returned malformed JSON") from None


def parse_call(body):
    try:
        value = json.loads(body)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def matches_call(call, target, tool, expected):
    if not call or call.get("name") != tool or not isinstance(call.get("arguments"), dict):
        return False
    actual = call["arguments"]
    if tool == "set_flashlight":
        return actual.keys() == expected.keys() and actual["enabled"] is True
    task = actual.get("task")
    return actual.keys() == expected.keys() and isinstance(task, str) and bool(re.fullmatch(
        rf"(?:请|帮我|请帮我)?(?:打开|启动|进入)(?:手机上(?:的)?)?{target}(?:应用|页面|入口)?[。！! ]*", task.strip()
    ))


def confirms(text, target):
    for sentence in re.split(r"[。！？，!?；;\n]", text):
        if re.search(r"没|未|失败|无法|不能|正在", sentence):
            continue
        if re.search(
            rf"(?:已(?:经)?(?:为你|帮你)?(?:成功)?(?:打开|开启|启动)(?:了)?(?:{target})?"
            rf"|(?:{target})[^。]{{0,8}}(?:打开|开启|启动)(?:了|成功)|(?:打开|开启)(?:了|成功))",
            sentence,
        ):
            return True
    return False


def run_case(opener, args, name, path, destination):
    target, tool, expected = CASES[name]
    chunks = media_chunks(path)
    video_id = uuid4().hex
    receipt = f"<backend>{target}已打开。</backend>"
    receipt_at = None
    scheduled_at = None
    next_index = 0
    raw = ""
    calls = []
    before, after, errors = [], [], []
    overrides = {}
    if args.decode_mode:
        overrides["decode_mode"] = args.decode_mode
    if args.max_new_speak_tokens:
        overrides["max_new_speak_tokens_per_chunk"] = str(args.max_new_speak_tokens)
    with (destination / f"{name}.jsonl").open("x", encoding="utf-8", buffering=1) as trace:
        try:
            tail = args.wait_chunks + args.tail_chunks
            for index, (audio, image) in enumerate(chain(chunks, repeat(chunks[-1], tail))):
                next_index = index + 1
                fields = {"audio_data": audio, "img_data": image, **overrides}
                if index == 0:
                    fields["chunk_size"] = "500"
                if index == scheduled_at:
                    fields["text_data"] = receipt
                    receipt_at = index
                started = time.monotonic()
                result = send(opener, args, video_id, index, **fields)
                elapsed_ms = round((time.monotonic() - started) * 1000)
                visible = result.get("text", "")
                fragment = result.get("raw_text")
                if not isinstance(visible, str) or not isinstance(fragment, str):
                    raise RuntimeError("PA endpoint did not return text and raw_text for delegate tracing")
                raw += fragment
                blocks = list(DELEGATE.finditer(CONTROLS.sub("", raw)))
                emitted = []
                for block in blocks[len(calls):]:
                    call = parse_call(block[1])
                    matched = matches_call(call, target, tool, expected)
                    event = {"close_chunk": index, "call": call, "matched": matched}
                    calls.append(event)
                    emitted.append(event)
                    if matched and scheduled_at is None:
                        scheduled_at = max(len(chunks), index + args.wait_chunks + 1)
                (before if receipt_at is None else after).append(visible)
                print(json.dumps({"trace_id": str(index), "input": "fixture" if index < len(chunks) else "tail",
                                  "backend": fields.get("text_data"), "text": visible, "raw_text": fragment,
                                  "is_listen": result["is_listen"], "end_of_turn": result.get("end_of_turn"),
                                  "delegate_events": emitted, "latency_ms": elapsed_ms}, ensure_ascii=False), file=trace)
        except RuntimeError as error:
            errors.append(str(error))
        finally:
            if next_index:
                try:
                    send(opener, args, video_id, next_index, clear_flg="1")
                    print(json.dumps({"trace_id": str(next_index), "clear_flg": 1}), file=trace)
                except RuntimeError as error:
                    errors.append(f"Session cleanup failed: {error}")

    normalized = CONTROLS.sub("", raw)
    remainder = DELEGATE.sub("", normalized)
    if re.search(r"</?delegate(?:>|$)", remainder) or any(call["call"] is None for call in calls):
        errors.append("Malformed or unclosed delegate")
    if len(calls) != 1 or not calls[0]["matched"]:
        errors.append("Expected exactly one delegate with matching tool and arguments")
    if confirms("".join(before), target):
        errors.append("Spoken success before backend receipt")
    if receipt_at is None:
        errors.append("Backend receipt was not injected")
    elif not confirms("".join(after), target):
        errors.append("No spoken success after backend receipt")
    return {"case": name, "video_id": video_id, "passed": not errors, "expected_tool": tool,
            "expected_arguments": expected, "backend_chunk": receipt_at, "delegate_events": calls, "errors": errors}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-name", default=os.environ.get("VENUS_PA_APP_NAME"))
    parser.add_argument("--flashlight-media", type=Path, required=True)
    parser.add_argument("--taobao-media", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/pa_delegate"))
    parser.add_argument("--wait-chunks", type=int, default=2)
    parser.add_argument("--tail-chunks", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--decode-mode", choices=("greedy", "sampling"))
    parser.add_argument("--max-new-speak-tokens", type=int)
    args = parser.parse_args(argv)
    args.endpoint = os.environ.get("VENUS_PA_ENDPOINT", "")
    try:
        endpoint = urlsplit(args.endpoint)
        endpoint.port
    except ValueError:
        parser.error("VENUS_PA_ENDPOINT is malformed")
    loopback = endpoint.hostname in {"localhost", "127.0.0.1", "::1"}
    if not endpoint.hostname or endpoint.username is not None or endpoint.password is not None or not (
        endpoint.scheme == "https" or endpoint.scheme == "http" and loopback
    ):
        parser.error("Set VENUS_PA_ENDPOINT to an HTTPS endpoint or a local HTTP endpoint")
    if args.wait_chunks < 0 or args.tail_chunks < 1 or args.timeout <= 0 or (
        args.max_new_speak_tokens is not None and args.max_new_speak_tokens < 1
    ):
        parser.error("Use a nonnegative wait and positive tail, timeout and token limit")
    opener = build_opener(NoRedirect)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix="pa-", dir=args.output_dir))
    reports = []
    for name, path in (("flashlight", args.flashlight_media), ("taobao", args.taobao_media)):
        try:
            reports.append(run_case(opener, args, name, path, destination))
        except (OSError, RuntimeError) as error:
            reports.append({"case": name, "passed": False, "errors": [str(error)]})
    report = {"chunk_ms": 500, "wait_chunks": args.wait_chunks, "decode_mode": args.decode_mode,
              "max_new_speak_tokens": args.max_new_speak_tokens, "cases": reports}
    summary = destination / "summary.json"
    summary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for entry in reports:
        print(f"{entry['case']}: {'PASS' if entry['passed'] else 'FAIL'}")
        for error in entry["errors"]:
            print(f"  {error}")
    print(summary)
    return 0 if all(entry["passed"] for entry in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
