from __future__ import annotations

import asyncio
import base64
import json
import math
import ssl
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf
import librosa
import websockets


# Match the backend's minicpmo_audio_chunk_seconds. The bundled service uses
# 500 ms frames (12000 output samples). An external service may use 1000 ms.
# Raw TTS deltas can be shorter or longer at turn boundaries; ``pending`` below
# carries them across fixed-size timeline frames without changing their order.
# A client/backend mismatch (e.g. 500 ms client against a 1 s backend) makes
# `streaming_generate` return one-audio-one-listen alternation or all-silence,
# because the engine only advances its unit on whole backend-sized inputs.
FRAME_MS = 500
SEND_SR = 16_000
RECV_SR = 24_000

TX_SAMP = int(SEND_SR * FRAME_MS / 1000)
RX_SAMP = int(RECV_SR * FRAME_MS / 1000)


class EmptyResponseTextError(RuntimeError):
    """The backend listened for the whole sample without producing a reply."""


def build_minicpmo_backend_ws_url(url: str) -> str:
    """
    Build websocket URL for direct py_backend/server.py connection.


    Output:
        ws://host:port/backend
        or
        wss://host:port/backend
    """
    url = url.strip()

    if not url:
        raise ValueError("server_url is empty")

    if "://" not in url:
        url = "ws://" + url

    parts = urlsplit(url)

    if parts.scheme == "http":
        scheme = "ws"
    elif parts.scheme == "https":
        scheme = "wss"
    elif parts.scheme in {"ws", "wss"}:
        scheme = parts.scheme
    else:
        raise ValueError(f"Unsupported URL scheme: {parts.scheme}")

    if not parts.netloc:
        raise ValueError(f"Invalid server_url: {url}")

    return urlunsplit(
        (
            scheme,
            parts.netloc,
            "/backend",
            "",
            "",
        )
    )


def build_backend_http_url(url: str) -> str:
    """Return the HTTP base URL for the backend session-close endpoint."""
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    parts = urlsplit(url)
    scheme = {"ws": "http", "wss": "https"}.get(parts.scheme, parts.scheme)
    if scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError(f"Invalid server_url: {url}")
    return urlunsplit((scheme, parts.netloc, "", "", "")).rstrip("/")


def close_backend_session(server_url: str, session_id: str, insecure_ssl: bool) -> None:
    """Synchronously wait for the backend to clean up this exact session."""
    request = Request(
        f"{build_backend_http_url(server_url)}/sessions/{session_id}/close",
        data=b'{"reason":"audio_inference_complete"}',
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    ssl_context = None
    if insecure_ssl and request.full_url.startswith("https://"):
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE
    with urlopen(request, timeout=90, context=ssl_context) as response:
        if not 200 <= response.status < 300:
            raise RuntimeError(f"session close failed with HTTP {response.status}")


def make_ssl_context(ws_url: str, insecure_ssl: bool = False):
    """
    For ws:// return None.
    For wss:// return SSL context.
    If using self-signed cert, pass --insecure_ssl.
    """
    if not ws_url.startswith("wss://"):
        return None

    if not insecure_ssl:
        return ssl.create_default_context()

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _mono(sig: np.ndarray) -> np.ndarray:
    return sig if sig.ndim == 1 else sig.mean(axis=1)


def _to_float32(sig: np.ndarray) -> np.ndarray:
    if sig.dtype == np.float32:
        return sig
    if sig.dtype == np.float64:
        return sig.astype(np.float32)
    if np.issubdtype(sig.dtype, np.integer):
        return sig.astype(np.float32) / 32768.0
    return sig.astype(np.float32)


def _float32_to_int16(sig: np.ndarray) -> np.ndarray:
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    sig = np.clip(sig, -1.0, 1.0)
    return (sig * 32767.0).astype(np.int16)


def _resample_float32(sig: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return sig.astype(np.float32, copy=False)

    sig = np.asarray(sig, dtype=np.float32)

    wav_rs = librosa.resample(
        sig,
        orig_sr=orig_sr,
        target_sr=target_sr,
    )

    return wav_rs.astype(np.float32, copy=False)


def _chunk(sig: np.ndarray, frame_len: int) -> List[np.ndarray]:
    pad = (-len(sig)) % frame_len
    if pad:
        sig = np.concatenate([sig, np.zeros(pad, dtype=sig.dtype)])
    return [sig[i : i + frame_len] for i in range(0, len(sig), frame_len)]


def _compact_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _audio_to_b64_float32(sig: np.ndarray) -> str:
    return base64.b64encode(sig.astype(np.float32).tobytes()).decode("utf-8")


def _load_audio_16k_mono(path: Path) -> np.ndarray:
    sig, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    sig = _to_float32(_mono(sig))
    return _resample_float32(sig, sample_rate, SEND_SR)


def _b64_to_audio_float32(audio_b64: str) -> np.ndarray:
    raw = base64.b64decode(audio_b64)
    return np.frombuffer(raw, dtype=np.float32)


class MiniCPMOBackendClient:
    """
    Direct client for OpenBMB MiniCPM-o-Demo py_backend/server.py.

    Protocol:
        1. First message: session.init
        2. Then send: input.append
        3. Receive:
            response.output.delta, kind = audio / text / listen / turn_eos
            session.created
            response.done
            session.closed

    Note:
        Do not connect this script to /v1/realtime?mode=audio.
        That route belongs to gateway.py, not py_backend/server.py.
    """

    def __init__(
        self,
        server_url: str,
        inp: Path,
        out: Path,
        system_prompt: str = "Streaming Omni Conversation.",
        wait_after_send: float = 10.0,
        post_silence_seconds: float = 5.0,
        response_timeout: float = 60.0,
        insecure_ssl: bool = False,
        length_penalty: float = 1.1,
        listen_prob_scale: float = 1.0,
        max_slice_nums: int = 1,
        text_out: Optional[Path] = None,
        ref_audio: Optional[np.ndarray] = None,
        frame_ms: int = 0,
        output_write: bool = True,
    ):
        self.server_url = server_url
        self.inp = inp
        self.out = out
        self.partial_out = out.with_name(f"{out.stem}.part{out.suffix}")
        self.transcript_out = out.with_suffix(".txt")
        self.system_prompt = system_prompt
        self.wait_after_send = wait_after_send
        self.post_silence_seconds = post_silence_seconds
        self.response_timeout = response_timeout
        self.insecure_ssl = insecure_ssl
        self.length_penalty = length_penalty
        self.listen_prob_scale = listen_prob_scale
        self.max_slice_nums = max_slice_nums
        self.text_out = text_out
        self.output_write = output_write
        # Full-duplex streaming frame length.  0 means "use module default" so
        # batch runs and ad-hoc runs can pass one consistent value that matches
        # the backend's minicpmo_audio_chunk_seconds (see FRAME_MS).
        self.frame_ms = frame_ms if frame_ms and frame_ms > 0 else FRAME_MS
        self.rx_samp = int(RECV_SR * self.frame_ms / 1000)
        self.tx_samp = int(SEND_SR * self.frame_ms / 1000)
        self.ref_audio_base64 = (
            _audio_to_b64_float32(ref_audio) if ref_audio is not None else None
        )

        self.event_q: asyncio.Queue[dict] = asyncio.Queue()
        self.pending = np.zeros(0, dtype=np.float32)
        self.audio_delta_samples = 0
        self.text_parts: List[str] = []
        self.state_parts: List[str] = []
        self.delegate_parts: List[str] = []
        self.interrupt_input_ids: set[str] = set()
        self._speak_input_ids: set[str] = set()

        self.session_id: Optional[str] = None
        self.session_cleaned_up = False
        self.events = []
        self.started = time.monotonic()

    def _persist_transcript(self) -> None:
        """Checkpoint all text deltas received so far for crash recovery."""
        transcript = "".join(self.text_parts)
        if not transcript:
            return
        self.transcript_out.parent.mkdir(parents=True, exist_ok=True)
        self.transcript_out.write_text(transcript, encoding="utf-8")

    async def _receiver(self, ws):
        while True:
            try:
                msg_raw = await ws.recv()
            except websockets.ConnectionClosed:
                break
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[RECV_ERR] {e}", file=sys.stderr, flush=True)
                break

            if isinstance(msg_raw, bytes):
                print(f"[WARN] received raw bytes: {len(msg_raw)}", flush=True)
                continue

            try:
                msg = json.loads(msg_raw)
            except Exception:
                print(f"[WARN] non-json message: {msg_raw[:200]}", flush=True)
                continue

            await self.event_q.put(msg)

    async def _recv_one_json(self, ws, timeout: float = 1.0):
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

        if isinstance(raw, bytes):
            print(f"[WARN] received raw bytes during init: {len(raw)}", flush=True)
            return None

        try:
            return json.loads(raw)
        except Exception:
            print(f"[WARN] non-json init message: {raw[:200]}", flush=True)
            return None

    def _handle_event(self, msg: dict):
        typ = msg.get("type")
        event = {
            k: msg[k]
            for k in ("type", "kind", "input_id", "text", "session_id")
            if k in msg
        }
        event["elapsed_ms"] = round((time.monotonic() - self.started) * 1000, 2)
        self.events.append(event)

        if typ == "session.created":
            self.session_id = msg.get("session_id")
            print(
                f"[EVENT] session.created | session_id={self.session_id} | mode={msg.get('mode')}",
                flush=True,
            )
            return

        if typ == "response.output.delta":
            kind = msg.get("kind")
            input_id = str(msg.get("input_id", ""))

            if kind == "audio":
                # An audio delta starts or continues the assistant turn for
                # this input block.  Emit one state marker per block even if
                # the backend streams multiple audio chunks.
                if input_id not in self._speak_input_ids:
                    self.state_parts.append("<speak>")
                    self._speak_input_ids.add(input_id)
                audio_b64 = msg.get("audio")
                if audio_b64:
                    audio = _b64_to_audio_float32(audio_b64)
                    if audio.size > 0:
                        self.pending = np.concatenate([self.pending, audio])
                        self.audio_delta_samples += int(audio.size)
                        print(
                            f"[AUDIO] input_id={msg.get('input_id')} | "
                            f"samples={audio.size}",
                            flush=True,
                        )

            elif kind == "text":
                text = msg.get("text", "")
                if text:
                    # Some backends emit text without a preceding audio
                    # delta. Keep the state stream valid in that case too.
                    if input_id not in self._speak_input_ids:
                        self.state_parts.append("<speak>")
                        self._speak_input_ids.add(input_id)
                    self.state_parts.append(text)
                    self.text_parts.append(text)
                    self._persist_transcript()
                    print(text, end="", flush=True)

            elif kind == "listen":
                # ``listen`` is emitted both when the model is listening and
                # immediately after an audio response ends.  It is not an
                # interruption command, so previously received audio must be
                # kept for writing.
                self.state_parts.append("<listen>")
                print(f"[LISTEN] input_id={msg.get('input_id')}", flush=True)

            elif kind == "noop":
                # The backend processed a control-only unit with no text,
                # audio, or state transition.  It only acknowledges input_id.
                pass

            elif kind == "interrupt":
                if input_id not in self.interrupt_input_ids:
                    self.state_parts.append("<|interrupt|>")
                    self.interrupt_input_ids.add(input_id)
                print(f"[INTERRUPT] input_id={msg.get('input_id')}", flush=True)

            elif kind == "delegate":
                delegate_text = msg.get("text", "")
                if delegate_text in self.delegate_parts:
                    print(
                        f"[INFO] ignored duplicate delegate for input_id={msg.get('input_id')}",
                        flush=True,
                    )
                    return
                self.delegate_parts.append(delegate_text)
                self.state_parts.append(f"<delegate>{delegate_text}</delegate>")
                print(
                    f"[DELEGATE] input_id={msg.get('input_id')} | {delegate_text}",
                    flush=True,
                )

            else:
                if kind is not None:
                    print(f"[DELTA] kind={kind}", flush=True)

            return

        if typ in {
            "response.done",
            "response.output.done",
            "session.closed",
        }:
            print(f"[EVENT] {typ}", flush=True)
            return

        if typ == "error":
            print(f"[ERROR] {msg}", file=sys.stderr, flush=True)
            return

        # 调试协议时可以打开。
        # print(f"[EVENT] {msg}", flush=True)

    async def _drain_events(self) -> None:
        while True:
            try:
                msg = self.event_q.get_nowait()
            except asyncio.QueueEmpty:
                return
            self._handle_event(msg)

    async def _wait_for_response(self, input_id: str, timeout: float = 60.0) -> str:
        """Wait until the backend has processed one input chunk.

        The backend handles ``input.append`` serially.  Waiting here keeps
        offline replay synchronized with backend generation instead of writing
        silence before the corresponding WebSocket response arrives.  A
        ``noop`` acknowledges a control-only generation with no output.
        """
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"response timeout for {input_id}")

            try:
                msg = await asyncio.wait_for(self.event_q.get(), timeout=remaining)
            except asyncio.TimeoutError as exc:
                raise TimeoutError(f"response timeout for {input_id}") from exc
            self._handle_event(msg)

            typ = msg.get("type")
            if typ == "error":
                raise RuntimeError(f"backend error for {input_id}: {msg}")
            if typ == "session.closed":
                raise RuntimeError(
                    f"backend closed session while processing {input_id}"
                )

            if (
                typ == "response.output.delta"
                and msg.get("input_id") == input_id
                and msg.get("kind")
                in {"audio", "listen", "interrupt", "delegate", "noop"}
            ):
                return str(msg["kind"])

    def _pop_output_frame(self) -> np.ndarray:
        if len(self.pending) >= self.rx_samp:
            frame = self.pending[: self.rx_samp]
            self.pending = self.pending[self.rx_samp :]
            return frame.astype(np.float32)

        if len(self.pending) > 0:
            frame = np.zeros(self.rx_samp, dtype=np.float32)
            frame[: len(self.pending)] = self.pending
            self.pending = np.zeros(0, dtype=np.float32)
            return frame

        return np.zeros(self.rx_samp, dtype=np.float32)

    def _flush_pending_output(self, fout) -> None:
        """Consume pending samples, writing them when an output sink is enabled."""
        while len(self.pending) > 0:
            frame = self._pop_output_frame()
            if fout is not None:
                fout.write(_float32_to_int16(frame))

    def _validated_transcript(self, input_frames_sent: int) -> str:
        """Return transcript text or fail the attempt so it can be retried."""
        transcript = "".join(self.text_parts)
        if (
            transcript.strip()
            or self.delegate_parts
            or getattr(self, "interrupt_input_ids", set())
        ):
            return transcript
        raise EmptyResponseTextError(
            "backend completed "
            f"{input_frames_sent} input frames without response text or delegate "
            f"(audio_output_samples={self.audio_delta_samples})"
        )

    async def _init_session(self, ws):
        """
        py_backend/server.py requires the first websocket message to be session.init.
        """
        init_msg = {
            "type": "session.init",
            "payload": {
                "mode": "full_duplex",
                "system_prompt": self.system_prompt,
                "config": {
                    "length_penalty": self.length_penalty,
                    "listen_prob_scale": self.listen_prob_scale,
                    "chunk_ms": self.frame_ms,
                    "sample_rate": SEND_SR,
                },
            },
        }
        if self.ref_audio_base64 is not None:
            init_msg["payload"]["voice"] = {
                "ref_audio_base64": self.ref_audio_base64,
            }

        await ws.send(_compact_json(init_msg))

        start = time.time()
        while time.time() - start < 60.0:
            msg = await self._recv_one_json(ws, timeout=1.0)
            if msg is None:
                continue

            typ = msg.get("type")
            print(f"[SESSION_EVENT] {typ}", flush=True)

            self._handle_event(msg)

            if typ == "session.created":
                return

            if typ == "session.closed":
                raise RuntimeError(f"session closed during init: {msg}")

            if typ == "error":
                raise RuntimeError(f"session init error: {msg}")

        raise TimeoutError("session.created timeout")

    async def _stream(self):
        wav, sr = sf.read(self.inp, dtype="float32", always_2d=False)
        wav = _mono(wav)
        wav = _to_float32(wav)
        wav = _resample_float32(wav, sr, SEND_SR)

        tx_frames = _chunk(wav, self.tx_samp)

        ws_url = build_minicpmo_backend_ws_url(self.server_url)
        ssl_ctx = make_ssl_context(ws_url, insecure_ssl=self.insecure_ssl)

        print(f"[CONNECT] {ws_url}", flush=True)

        if self.output_write:
            self.partial_out.unlink(missing_ok=True)
        # An empty attempt must not leave a transcript from an older run that
        # makes the sample look successful.
        txt_path = self.transcript_out
        txt_path.unlink(missing_ok=True)

        async with websockets.connect(
            ws_url,
            max_size=128 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
            ssl=ssl_ctx,
        ) as ws:
            # 注意：py_backend/server.py 不会先发 queue_done。
            # 第一条消息必须是 session.init。
            await self._init_session(ws)

            recv_task = asyncio.create_task(self._receiver(ws))

            self.out.parent.mkdir(parents=True, exist_ok=True)

            output_context = (
                sf.SoundFile(
                    self.partial_out,
                    "w",
                    samplerate=RECV_SR,
                    channels=1,
                    subtype="PCM_16",
                )
                if self.output_write
                else nullcontext()
            )
            with output_context as fout:
                frame_dur = self.frame_ms / 1000.0

                async def process_input_frame(
                    input_id: str,
                    frame: np.ndarray,
                ) -> str:
                    msg = {
                        "type": "input.append",
                        "input": {
                            "input_id": input_id,
                            # py_backend/server.py 支持 audio / audio_base64 / audio_data。
                            # 这里沿用 audio，内容是 base64(float32 PCM)。
                            "audio": _audio_to_b64_float32(frame),
                            "max_slice_nums": self.max_slice_nums,
                        },
                    }

                    frame_started = time.monotonic()
                    await ws.send(_compact_json(msg))

                    # The server processes input.append serially.  Do not
                    # write a zero frame merely because its response has not
                    # arrived yet.
                    response_kind = await self._wait_for_response(
                        input_id,
                        timeout=self.response_timeout,
                    )

                    out_frame = self._pop_output_frame()
                    if fout is not None:
                        fout.write(_float32_to_int16(out_frame))

                    # Preserve real-time pacing only when the backend was
                    # faster than the configured duplex input unit.
                    remaining = frame_dur - (time.monotonic() - frame_started)
                    if remaining > 0:
                        await asyncio.sleep(remaining)
                    return response_kind

                assistant_spoke = False
                for idx, frame in enumerate(tx_frames):
                    response_kind = await process_input_frame(
                        f"chunk_{idx:06d}",
                        frame,
                    )
                    if response_kind == "delegate":
                        continue
                    if response_kind == "interrupt":
                        assistant_spoke = False
                        continue
                    if response_kind == "audio":
                        assistant_spoke = True

                # The backend only advances duplex generation when it receives
                # input.append.  Send silence after the user's audio so an
                # in-progress assistant turn can finish instead of being cut
                # off at the final user chunk.
                tail_frames = math.ceil(
                    max(0.0, self.post_silence_seconds) / frame_dur
                )
                silence_frame = np.zeros(self.tx_samp, dtype=np.float32)
                tail_idx = 0
                while tail_idx < tail_frames:
                    response_kind = await process_input_frame(
                        f"tail_{tail_idx:06d}",
                        silence_frame,
                    )
                    tail_idx += 1
                    if response_kind == "delegate":
                        continue
                    if response_kind == "interrupt":
                        assistant_spoke = False
                        continue
                    if response_kind == "audio":
                        assistant_spoke = True
                    elif assistant_spoke:
                        print("[INFO] assistant turn completed", flush=True)
                        break

                # Input responses are synchronized above.  This optional
                # tail only captures audio that was already generated but is
                # still buffered by the WebSocket; it never pads with silence.
                flush_until = time.monotonic() + self.wait_after_send

                while time.monotonic() < flush_until:
                    await self._drain_events()
                    if len(self.pending) >= self.rx_samp:
                        out_frame = self._pop_output_frame()
                        if fout is not None:
                            fout.write(_float32_to_int16(out_frame))
                        continue

                    remaining = flush_until - time.monotonic()
                    try:
                        msg = await asyncio.wait_for(
                            self.event_q.get(),
                            timeout=min(frame_dur, remaining),
                        )
                    except asyncio.TimeoutError:
                        continue
                    self._handle_event(msg)

                # Final partial and overflow TTS chunks are still valid model
                # output. Drain all of them instead of writing only one frame.
                self._flush_pending_output(fout)

            # WebSocket disconnect alone starts cleanup asynchronously. Wait
            # for the unary close endpoint so the next sample cannot race it
            # and be rejected with "backend already has an active session".
            if self.session_id is not None:
                try:
                    await asyncio.to_thread(
                        close_backend_session,
                        self.server_url,
                        self.session_id,
                        self.insecure_ssl,
                    )
                    self.session_cleaned_up = True
                except Exception as exc:
                    print(
                        f"[WARN] explicit session cleanup failed for "
                        f"{self.session_id}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
            recv_task.cancel()

            try:
                await recv_task
            except asyncio.CancelledError:
                pass
            # The receiver may already have queued the final text delta when
            # cancellation was requested. Process it before publishing the
            # final transcript and WAV.
            await self._drain_events()

        # A listen-only session is a failed inference attempt for these
        # benchmark tasks. Validate after backend cleanup but before publishing
        # the part WAV, so run_sequential can safely retry with a fresh session.
        transcript_text = self._validated_transcript(len(tx_frames) + tail_idx)

        if transcript_text.strip():
            self._persist_transcript()

        record: Dict[str, Any] = {
            "input_path": str(self.inp),
            "task": self.inp.parent.parent.name,
            "sample_id": self.inp.parent.name,
            "session_id": self.session_id,
            "text": "".join(self.state_parts),
            "transcript_text": transcript_text,
            "delegate_instructions": self.delegate_parts,
            "delegate_count": len(self.delegate_parts),
            "audio_output": self.audio_delta_samples > 0,
            "audio_output_samples": self.audio_delta_samples,
            "audio_output_written": self.output_write,
            "audio_output_path": str(self.out) if self.output_write else None,
            "text_output_path": str(self.text_out) if self.text_out else None,
            "source_sample_rate": SEND_SR,
            "chunk_ms": self.frame_ms,
            "source_input_seconds": round(len(wav) / SEND_SR, 3),
        }
        if self.text_out is not None:
            self.text_out.parent.mkdir(parents=True, exist_ok=True)
            self.text_out.write_text(_compact_json(record) + "\n", encoding="utf-8")

        output_summary = "audio write disabled"
        if self.output_write:
            output_summary = (
                f"output len = {sf.info(self.partial_out).duration:.2f}s | "
                f"output = {self.out.name}"
            )
            self.partial_out.replace(self.out)
        print(
            f"\n[DONE] input len = {len(wav) / SEND_SR:.2f}s | {output_summary}",
            flush=True,
        )
        return record

    def run(self):
        try:
            return asyncio.run(self._stream())
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"[ERR] {self.inp.name}: {type(e).__name__}", file=sys.stderr, flush=True)
            if self.output_write:
                self.partial_out.unlink(missing_ok=True)
            if self.session_id is not None and not self.session_cleaned_up:
                try:
                    close_backend_session(
                        self.server_url, self.session_id, self.insecure_ssl
                    )
                except Exception as cleanup_exc:
                    print(
                        f"[WARN] cleanup after failed inference could not close "
                        f"{self.session_id}: {cleanup_exc}",
                        file=sys.stderr,
                        flush=True,
                    )
            record = {
                "input_path": str(self.inp),
                "task": self.inp.parent.parent.name,
                "sample_id": self.inp.parent.name,
                "session_id": self.session_id,
                "text": "".join(self.state_parts),
                "transcript_text": "".join(self.text_parts),
                "delegate_instructions": self.delegate_parts,
                "delegate_count": len(self.delegate_parts),
                "audio_output": False,
                "audio_output_written": False,
                "audio_output_path": str(self.out) if self.output_write else None,
                "text_output_path": str(self.text_out) if self.text_out else None,
                "error_type": type(e).__name__,
                "error": str(e),
            }
            if self.text_out is not None:
                self.text_out.parent.mkdir(parents=True, exist_ok=True)
                self.text_out.write_text(_compact_json(record) + "\n", encoding="utf-8")
            return record
