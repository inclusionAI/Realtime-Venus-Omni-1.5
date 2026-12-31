"""Local browser transport. A single CUDA owner serializes model calls."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import hashlib
import logging
import math
import secrets
import tempfile
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from websockets.exceptions import WebSocketException

from .. import MODEL_NAME, __version__
from ..model import daily_link as bridge
from . import media

STATIC = Path(__file__).resolve().parents[1] / "web"
UPLOAD_MB = 200
LOG = logging.getLogger("uvicorn.error")


def same_origin(request):
    if request.headers.get("sec-fetch-site") not in {None, "none", "same-origin"}:
        return False
    origins = request.headers.getlist("origin")
    scheme = {"ws": "http", "wss": "https"}.get(request.url.scheme, request.url.scheme)
    return not origins or origins == [f"{scheme}://{request.headers.get('host')}"]


def _assistant_name(protocols):
    """Read an optional UTF-8 name without putting it in the request URL."""
    fields = [p.removeprefix("assistant.") for p in protocols if p.startswith("assistant.")]
    if not fields:
        return bridge.DEFAULT_ASSISTANT_NAME
    if len(fields) != 1 or "venus-v1" not in protocols or not 0 < len(fields[0]) <= 172:
        raise ValueError("Invalid assistant name")
    data = fields[0] + "=" * (-len(fields[0]) % 4)
    value = base64.b64decode(data, altchars=b"-_", validate=True).decode("utf-8")
    return bridge.normalize_assistant_name(value)


class Session:
    def __init__(self, cfg, model, pool, ws, mode, source, provider="", api_profile=None,
                 *, assistant_name=bridge.DEFAULT_ASSISTANT_NAME, share_frames=False, language="zh"):
        self.assistant_name = assistant_name
        self.language = language
        self.api_profile = api_profile
        self.provider = provider
        self.cfg, self.model, self.pool = cfg, model, pool
        self.ws, self.mode, self.source = ws, mode, source
        self.video = mode == "camera" or source == "video"
        self.share_frames = share_frames is True and provider == "codex" and self.video
        self.sid, self.token = secrets.token_hex(12), secrets.token_urlsafe(32)
        self.inputs = asyncio.Queue(maxsize=8)
        self.outputs = asyncio.Queue(maxsize=64)
        self.loop = asyncio.get_running_loop()
        self.upload = self.loop.create_future()
        self.claimed = self.closed = False
        self.index = 0
        self.link = None
        self.temp = contextlib.ExitStack()

    def emit(self, event):
        # Called on the GPU thread during vocoding, including the final drain.
        if event.get("type") in {"tool_call", "tool_event", "tool_result"} and not self.provider:
            return
        if not self.closed:
            pending = asyncio.run_coroutine_threadsafe(
                self.outputs.put(event), self.loop
            )
            try:
                pending.result(timeout=5)
            except TimeoutError:
                pending.cancel()
                raise

    async def send(self):
        while True:
            item = await self.outputs.get()
            await asyncio.wait_for(self.ws.send_json(item), 10)

    async def receive(self):
        jpeg, audio = None, None
        while True:
            packet = await self.ws.receive_json()
            if not isinstance(packet, dict):
                raise TypeError("Malformed event")
            kind = packet.get("type")
            if kind == "stop_session":
                return
            if kind == "playback_ack":
                continue
            if kind == "playback_stats":
                if self.cfg.trace:
                    metrics = {
                        k: v
                        for k, v in packet.items()
                        if k
                        in (
                            "chunk_index",
                            "gap_ms",
                            "rebuffer_ms",
                            "duration_ms",
                            "lead_ms",
                        )
                        and type(v) in (float, int)
                        and math.isfinite(v)
                    }
                    LOG.info("playback %s %s", self.sid[:8], json.dumps(metrics))
                continue
            if kind == "video_frame" and self.mode == "camera":
                jpeg = media.camera_frame(packet.get("data"))
            elif kind == "audio" and self.source == "live":
                rate = packet.get("sample_rate")
                if audio is None:
                    audio = media.LiveAudio(rate)
                if rate != audio.rate:
                    raise ValueError("Sample rate changed during recording")
                for wave in audio.append(packet.get("format"), packet.get("data")):
                    await asyncio.wait_for(self.inputs.put((wave, jpeg)), 5)
            else:
                raise ValueError("Unexpected session event")

    async def gpu(self, fn, *args):
        def call():
            try:
                return fn(*args)
            except SystemExit as exc:
                raise RuntimeError("Upstream inference aborted") from exc

        return await self.loop.run_in_executor(self.pool, call)

    async def step(self, wave, jpeg):
        start = time.perf_counter()
        image = jpeg if getattr(self.model, "accepts_jpeg", False) else media.image_from_bytes(jpeg)
        feedback = public = None
        if self.link:
            pcm = (np.clip(wave, -1, 1) * 32767).astype("<i2").tobytes()
            # The model still receives the frame. Sharing it with the delegated backend requires separate consent.
            feedback = await self.link.before(self.index, pcm, jpeg if self.share_frames else None)
        args = (self.link.reply_to,) if self.link else ()
        result = await self.gpu(self.model.think, wave, image, feedback, *args)
        if self.link:
            public = (await self.link.after(self.index, result, self.outputs)).public_ids
        details = await self.gpu(self.model.speak, result, self.index, public)
        if self.cfg.trace:
            LOG.info(
                "unit %s %s",
                self.sid[:8],
                json.dumps(
                    dict(
                        i=self.index,
                        video=bool(jpeg),
                        listen=bool(result.get("is_listen")),
                        merged_ms=round((time.perf_counter() - start) * 1000, 1),
                        **details,
                    )
                ),
            )
        self.index += 1
        return (
            result.get("is_listen")
            and not details["active"]
            and not (self.link and self.link.pending)
        )

    async def feed(self):
        if self.source == "live":
            while True:
                await self.step(*await self.inputs.get())
        wave, frames = await self.upload
        count = max(math.ceil(len(wave) / media.UNIT), len(frames))
        start = self.loop.time()
        quiet = 0
        previous = start
        # A delegated task can take longer than the normal two-minute file tail.
        for index in range(count + (3720 if self.provider else 240)):
            # Pace the file, then let the model finish the reply on silent input.
            if index < count:
                await asyncio.sleep(
                    max(0, start + 0.5 * (index + 1) - self.loop.time())
                )
                await self.outputs.put(
                    {
                        "type": "media_status",
                        "state": "feeding",
                        "seconds": (index + 1) / 2,
                    }
                )
            elif self.link and self.link.pending:
                # Keep listening at 2 Hz while a task runs. Do not add 500 ms to every RPC.
                await asyncio.sleep(max(0, 0.5 - (self.loop.time() - previous)))
            previous = self.loop.time()
            idle = await self.step(*media.file_unit(wave, frames, index))
            quiet = quiet + 1 if idle else 0
            if index + 1 >= count + 10 and quiet >= 3:
                break
        self.temp.close()
        await self.gpu(self.model.finish, False)
        await self.outputs.put(
            {
                "type": "media_status",
                "state": "complete",
                "seconds": len(wave) / media.RATE,
            }
        )
        # Keep the session alive until the browser plays queued audio and stops.
        await asyncio.Future()

    async def run(self):
        ctx = (
            bridge.connect(self.cfg, tokenizer=self.model.tokenizer, agent=self.provider,
                           api_profile=self.api_profile, assistant_name=self.assistant_name,
                           share_frames=self.share_frames, language=self.language)
            if self.cfg.harness
            else contextlib.nullcontext()
        )
        async with ctx as self.link:
            tasks = []
            try:
                await self.gpu(
                    self.model.begin,
                    self.video,
                    self.link.prompt if self.link else None,
                    self.emit,
                )
                await self.ws.send_json(
                    {
                        "type": "ready",
                        "session_id": self.sid,
                        "upload_token": self.token,
                        "model": MODEL_NAME,
                        "input_source": self.source,
                        "agent": self.provider,
                        "share_frames": self.share_frames,
                        "assistant_name": self.assistant_name,
                        "language": self.language,
                        "tools": list(self.link.session.registry.names) if self.link else [],
                        "tool_definitions": self.link.tool_definitions if self.link else [],
                        "prompt_sha256": getattr(self.model, "digest", None),
                        "playback_buffer": {
                            "rebuffer_ms": 0,
                            "rebuffer_max_wait_ms": 0,
                        },
                    }
                )
                tasks = [
                    asyncio.create_task(fn())
                    for fn in (self.receive, self.send, self.feed)
                ]
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                self.closed = True
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                self.temp.close()
                await self.gpu(self.model.finish, True)


def create_app(config, model, pool):
    # The host freezes the catalog before serving. Standalone hosts may supply a module.
    from harness.tools import load_catalog

    if config.harness and getattr(config, "tool_catalog", None) is None:
        config.tool_catalog = load_catalog(getattr(config, "tools_module", None),
                                           data_file=getattr(config, "harness_data", None))
    catalog = getattr(config, "tool_catalog", None)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        # Drop idle tab credentials even after the user has closed the browser.
        profiles = getattr(getattr(config, "agent", None), "profiles", None)
        if profiles is None:
            yield
            return

        async def cleanup():
            while True:
                await asyncio.sleep(60)
                profiles.expire()

        task = asyncio.create_task(cleanup())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    current = None

    @app.middleware("http")
    async def private_page(request, call_next):
        response = await call_next(request)
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def home():
        return FileResponse(
            STATIC / "index.html", headers={"Cache-Control": "no-store"}
        )

    @app.get("/api/tools")
    async def preview_tools(request: Request):
        if not same_origin(request):
            raise HTTPException(403, "Invalid origin")
        tools = bridge.tool_catalog(catalog) if config.harness else {"direct": []}
        return JSONResponse(tools, headers={"Cache-Control": "no-store"})

    @app.get("/health")
    @app.get("/api/status")
    async def health(request: Request):
        if not same_origin(request):
            raise HTTPException(403, "Invalid origin")
        agent = getattr(config, "agent", None)
        inspect_agents = agent is not None and request.url.path == "/api/status"
        probe_codex = inspect_agents and request.query_params.get("codex") == "1"
        status = asyncio.create_task(agent.status()) if probe_codex else None
        active = current
        configured, busy = True, bool(active)
        if active is None and hasattr(model, "probe"):
            try:
                configured, busy = await asyncio.wait_for(asyncio.to_thread(model.probe), 3.5)
            except (OSError, RuntimeError, TimeoutError, WebSocketException):
                configured = False
        agents = await status if status else (agent.profiles.public() if inspect_agents else {})
        provider = active.provider if active else ""
        enabled = bool(provider)
        tools = list(bridge.names(enabled, catalog)) if config.harness else []
        prompt = (active.link.prompt if active and active.link else bridge.describe(provider, catalog)) if config.harness else ""
        return JSONResponse({
            "agents": agents,
            "agent": provider,
            "delegate_ticket": agent.ticket if inspect_agents else None,
            "model": MODEL_NAME,
            "version": __version__,
            "model_type": "omni",
            "checkpoint": MODEL_NAME,
            "voice": "HT_ref_audio.wav",
            "system_prompt": f"pa-{provider}" if enabled else "pa-daily",
            "tools": tools,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "tool_display": bool(tools),
            "tool_execution": bool(tools),
            "decode_mode": "sampling",
            "force_listen_count": 6,
            "max_new_speak_tokens_per_chunk": 128,
            "delegate_allowed": bool(tools),
            "reference_in_prompt": True,
            "configured": configured,
            "workers": {"thinker": configured, "talker": configured},
            "busy": busy,
            "harness": config.harness,
            "chunk_ms": 500,
            "video_fps": 2,
            "upload_limit_mb": UPLOAD_MB,
            "output_modalities": ["text", "audio"],
        }, headers={"Cache-Control": "no-store"})

    @app.post("/api/providers/{name}")
    async def save_provider(name: str, request: Request):
        local = getattr(config, "agent", None)
        if not (config.harness and local and request.headers.get("origin")
                and same_origin(request) and local.valid_ticket(request.headers.get("x-venus-ticket"))):
            raise HTTPException(403, "Invalid session")
        if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
            raise HTTPException(415, "Expected JSON")
        raw = bytearray()
        async for part in request.stream():
            if len(raw) + len(part) > 8192:
                raise HTTPException(413, "Request too large")
            raw.extend(part)
        try:
            handle = local.profiles.save(name, json.loads(raw))
        except (ValueError, TypeError, RecursionError):
            raise HTTPException(400, "Invalid provider settings") from None
        return JSONResponse({"token": handle}, headers={"Cache-Control": "no-store"})

    @app.post("/api/sessions/{sid}/{kind}")
    async def upload(sid: str, kind: str, request: Request):
        session = current
        token = request.headers.get("x-venus-session-token", "")
        if (
            not same_origin(request)
            or not session
            or session.sid != sid
            or not token.isascii()
            or not secrets.compare_digest(session.token, token)
        ):
            raise HTTPException(403, "Invalid session")
        if (
            session.claimed
            or session.closed
            or (session.source, kind)
            not in {("audio_file", "audio"), ("video", "video")}
        ):
            raise HTTPException(409, "Unexpected upload")
        session.claimed = True
        try:
            with contextlib.ExitStack() as files:
                tmp = files.enter_context(
                    tempfile.TemporaryDirectory(dir=config.runtime / "tmp")
                )
                path = Path(tmp) / "input"
                with path.open("wb") as handle:
                    async for block in request.stream():
                        if session.closed:
                            raise HTTPException(409, "Session closed")
                        if handle.tell() + len(block) > UPLOAD_MB * 1024**2:
                            raise HTTPException(
                                413, "File exceeds 200 MB / 文件超过 200 MB"
                            )
                        handle.write(block)
                wave, paths = await asyncio.to_thread(
                    media.read_file, path, session.video
                )
                if session.closed or session.upload.done():
                    raise HTTPException(409, "Session closed")
                session.temp.enter_context(files.pop_all())
                session.upload.set_result((wave, paths))
            return {"ok": True}
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(
                422, "Invalid media / 请检查文件格式、时长和音轨"
            ) from exc
        finally:
            if not session.upload.done():
                session.claimed = False

    @app.websocket("/ws")
    async def connect(ws: WebSocket, mode: str = "audio", source: str = "live",
                      agent: str = "", language: str = "zh"):
        nonlocal current
        if language not in ("zh", "en") or len(ws.query_params.getlist("language")) > 1:
            await ws.close(code=1008)
            return
        grants = ws.query_params.getlist("share_frames")
        if grants and (grants != ["1"] or agent != "codex"
                       or (mode, source) not in {("camera", "live"), ("file", "video")}):
            await ws.close(code=1008)
            return
        if not same_origin(ws) or "delegate" in ws.query_params or (mode, source) not in {
            ("audio", "live"),
            ("camera", "live"),
            ("file", "video"),
            ("file", "audio_file"),
        }:
            await ws.close(code=1008)
            return
        protocols = ws.scope.get("subprotocols", [])
        await ws.accept(subprotocol="venus-v1" if "venus-v1" in protocols else None)
        try:
            assistant_name = _assistant_name(protocols)
        except ValueError:
            await ws.send_json({"type": "fatal_error", "code": "invalid_assistant_name"})
            await ws.close(code=1008)
            return
        api_profile = None
        if agent:
            ticket = next((v[6:] for v in protocols if v.startswith("venus.")), "")
            handle = next((v[9:] for v in protocols if v.startswith("provider.")), "")
            local = getattr(config, "agent", None)
            allowed = False
            if config.harness and local and "venus-v1" in protocols and ws.headers.get("origin"):
                allowed, api_profile = await local.authorize(agent, ticket, handle)
            if not allowed:
                await ws.send_json({"type": "fatal_error", "code": "agent_unavailable"})
                await ws.close(code=1008)
                return
        if current:
            await ws.send_json({"type": "fatal_error", "code": "busy"})
            await ws.close(code=1013)
            return
        current = Session(config, model, pool, ws, mode, source, agent, api_profile,
                          assistant_name=assistant_name, share_frames=bool(grants), language=language)
        try:
            await current.run()
        except bridge.Unavailable:
            await ws.send_json({"type": "fatal_error", "code": "agent_unavailable"})
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            LOG.error("Session %s failed (%s)", current.sid[:8], type(exc).__name__)
            with contextlib.suppress(RuntimeError, OSError, WebSocketDisconnect):
                await ws.send_json(
                    {
                        "type": "fatal_error",
                        "code": "session",
                        "error": "Session failed / 本次会话失败，请重试",
                    }
                )
        finally:
            current = None
            with contextlib.suppress(RuntimeError, OSError, WebSocketDisconnect):
                await ws.close()

    # Keep flat /static/app.js and logo URLs valid for already-open tabs.
    legacy = [("demos", f"web/{folder}") for folder in ("js", "css", "images")]
    app.mount("/static", StaticFiles(directory=STATIC, packages=legacy), name="static")
    return app
