"""Async model boundary for native 500 ms tools. No WebSocket or accelerator dependency."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from uuid import uuid4

from harness.core.engine.events import now_ms
from harness.core.contracts.models import (
    AudioChunk,
    DelegateRequest,
    InputMode,
    ResponseMode,
    VideoFrame,
)
from harness.core.output.result_manager import audio_rms

from harness.tools.batch import ToolBatch
from .direct import wants_camera
from .parser import NativeProtocol
from harness.tools.registry import ToolRegistry


@dataclass(frozen=True)
class BackendInput:
    """One private prefill after this unit's media and before sampling."""

    text: str
    token_ids: tuple[int, ...]
    work_id: str
    terminal: bool = True

    def append_to(self, media, embedding_table):
        """For a PyTorch prompt-embedding host. Does not mutate history or media."""
        import torch

        suffix = embedding_table[list(self.token_ids)].to(
            device=media.device, dtype=media.dtype
        )
        return torch.cat((media, suffix), dim=0)


@dataclass(frozen=True)
class Output:
    public_ids: tuple[int, ...] = ()
    work_id: str | None = None
    turn_ended: bool = False
    aborted: bool = False
    work_ids: tuple[str, ...] = ()
    # One ID per submitted call, including duplicates, in model token order.
    call_work_ids: tuple[str, ...] = ()


class OmniSession:
    """Single writer. Begin each 500 ms unit, sample, then consume only its generated IDs."""

    def __init__(self, owner, session_id: str, tokenizer, registry: ToolRegistry, *,
                 direct_general=False, polish_tools=False, share_frames=False):
        self.owner = owner
        self.session_id = session_id
        self.core = owner.delegate_harness
        self.execution = owner.execution_backend
        self.registry = registry
        self._direct_general = direct_general
        self._share_frames = share_frames is True and not self.execution.general_text_only
        self._polish_tools = polish_tools
        self.language = owner.config.language.value
        self.system_prompt = registry.system(self.language)
        self.protocol = NativeProtocol(tokenizer)
        self._last_unit = -1
        self._open = None
        self._listening = False
        self._batch = None
        self._snapshot = None
        self._reserved = None
        self._receiver = None
        self._origin = now_ms()
        self._closed = False
        self._injected = set()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.close()

    def _check(self):
        if self._closed:
            raise RuntimeError("Omni session closed")

    def _receive(self):
        if self._receiver is None:
            self._receiver = asyncio.create_task(
                self.core.next_delegate_result(self.session_id)
            )
        return self._receiver

    async def wait_ready(self, timeout_s=5):
        """Optional for offline hosts. The normal audio loop never waits for execution."""
        self._check()
        await asyncio.wait_for(asyncio.shield(self._receive()), timeout_s)

    async def begin_unit(
        self, index: int, pcm: bytes, frame: bytes | None = None
    ) -> BackendInput | None:
        """Ingest one 16 kHz mono PCM16 unit and optionally its already sampled JPEG."""
        self._check()
        if self._open is not None or index != self._last_unit + 1:
            raise ValueError(
                "expected the next contiguous 500 ms unit, starting at zero"
            )
        if not isinstance(pcm, bytes) or len(pcm) != 16000:
            raise ValueError("one unit requires 8,000 mono PCM16 samples")
        if frame is not None and (not isinstance(frame, bytes) or not frame):
            raise ValueError("invalid frame")
        self._open = index
        self._cutoff = self._origin + (index + 1) * 500
        audio = AudioChunk(pcm, self._cutoff - 500, self._cutoff)
        await self.core.ingest_user_audio(self.session_id, audio)
        if frame and self._share_frames:
            await self.core.ingest_user_video_frame(
                self.session_id, VideoFrame(frame, self._cutoff)
            )
        if not self._listening or self.protocol.busy:
            return None
        # Recheck the current frame. A result can be queued before speech resumes.
        gate = self.owner.config.result_management
        if (audio_rms(audio) or 0) > gate.speech_rms_threshold:
            return None
        receiver = self._receive()
        if not receiver.done():
            return None
        self._receiver = None
        result = receiver.result()
        if (
            result.delivery_id in self._injected
            or not self.execution.feedback.valid(result)
            or result.metadata.get("source_stale")
            or result.metadata.get("stale")
            or (result.expires_at_ms and now_ms() > result.expires_at_ms)
        ):
            await self.core.discard_feedback(self.session_id, result.delivery_id)
            self.execution.feedback.delivered(
                result.work_id, result.delivery_id, "superseded"
            )
            return None
        try:
            text, ids = self.protocol.encode_feedback(result.spoken_text)
        except ValueError:
            text, ids = self.protocol.encode_feedback(
                "The result could not be returned."
                if self.language == "en"
                else "该结果无法安全回传。"
            )
        self._reserved = result
        return BackendInput(
            text, ids, result.work_id, terminal=result.status != "pending"
        )

    async def finish_unit(self, index: int, generated_ids, *, forced=False) -> Output:
        """Commit input once. Never pass user IDs, cumulative history, or prefill IDs here."""
        self._check()
        if index <= self._last_unit:
            return Output()
        if self._open != index:
            raise ValueError("call begin_unit before finish_unit")
        parsed = self.protocol.read(generated_ids, forced=forced)
        self._last_unit, self._open = index, None
        if self._reserved:
            result, self._reserved = self._reserved, None
            # Receipt is for the model input only, never a playback confirmation.
            self._injected.add(result.delivery_id)
            self.execution.feedback.delivered(
                result.work_id, result.delivery_id, "injected"
            )
            # This host sends no playback ACK, so release the presentation lock here.
            await self.core.discard_feedback(self.session_id, result.delivery_id)
        self._listening = parsed.listening
        if parsed.aborted:
            await self._abort()
            return Output(parsed.public_ids, aborted=True)
        if not self.registry.names:
            # Keep private tokens hidden even if the model invents a disabled call.
            return Output(parsed.public_ids, turn_ended=parsed.ended)
        if parsed.opened and self._batch is None:
            self._snapshot = await self.core.capture_snapshot(
                self.session_id, self._cutoff
            )
            self._batch = ToolBatch(self.registry, self.core.scheduler, self.language,
                                    direct_general=self._direct_general, polish_tools=self._polish_tools,
                                    share_frames=self._share_frames)
        work_ids = []
        calls = []
        if self._batch is not None:
            for payload, offset in zip(parsed.blocks, parsed.offsets):
                self._batch.add(payload, offset)
            if parsed.ended:
                groups = self._batch.seal()
                try:
                    for batch in groups:
                        work_ids.append(await self._submit(batch))
                        calls.extend((offset, work_ids[-1]) for offset in batch.offsets)
                finally:
                    for batch in groups[len(work_ids) :]:
                        await batch.cancel()
                    self._batch = self._snapshot = None
        return Output(
            parsed.public_ids,
            work_ids[0] if work_ids else None,
            parsed.ended,
            work_ids=tuple(work_ids),
            call_work_ids=tuple(work_id for _, work_id in sorted(calls)),
        )

    async def _submit(self, batch):
        cfg = self.owner.config
        created = now_ms()
        snapshot = self._snapshot
        visual = batch.needs_backend and (
            not batch.direct_general or wants_camera(batch.objective)
        )
        if not visual or not batch.share_frames:
            # Text-only requests need no media. Do not retain ambient audio or video.
            snapshot = replace(
                snapshot,
                audio_chunks=(),
                video_segments=(),
                video_frames=(),
                input_files=(),
                played_tts_text="",
            )
        elif batch.direct_general:
            snapshot = replace(snapshot, audio_chunks=(), played_tts_text="")
        request = DelegateRequest(
            work_id=str(uuid4()),
            session_id=self.session_id,
            query=batch.objective,
            snapshot=snapshot,
            created_at_ms=created,
            expires_at_ms=created + cfg.delegate.result_ttl_ms,
            backend_name=cfg.default_backend,
            language=self.language,
            routing_locked=True,
            identity=cfg.default_identity,
            input_mode=InputMode.TEXT_MULTIMODAL if visual else InputMode.TEXT,
            response_mode=ResponseMode.SINGLE_STAGE,
            tool_batch=batch,
        )
        work_id = await self.core.submit_request(request)
        self._receive()
        return work_id

    async def _abort(self):
        if self._batch is not None:
            await self._batch.cancel()
        self._batch = self._snapshot = None

    def work(self, work_id):
        self._check()
        return self.execution.get_work_result(self.session_id, work_id)

    async def close(self):
        if self._closed:
            return
        self._closed = True
        if self._receiver:
            self._receiver.cancel()
            await asyncio.gather(self._receiver, return_exceptions=True)
        if self._reserved:
            self.execution.feedback.delivered(
                self._reserved.work_id, self._reserved.delivery_id, "unknown"
            )
        await self._abort()
        await self.core.close_session(self.session_id)
        self.execution.close_session_history(self.session_id)
