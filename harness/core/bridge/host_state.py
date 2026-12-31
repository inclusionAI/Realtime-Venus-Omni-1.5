"""Serving host contracts and local generation, playback and prefill state."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, runtime_checkable

from .contracts import BackendInjection, ModelStep
from .serving import (
    AudioFormat,
    GeneratedAudio,
    ModelOutputStep,
    PrefillAppend,
    PrefillApplied,
    SessionOpened,
)


class HostProtocolError(RuntimeError):
    """The serving or playback implementation broke an ordering fence."""


class AudioDisposition(str, Enum):
    """What the host did with audio attached to one model output step."""

    NONE = "none"
    QUEUED = "queued"
    SUPPRESSED = "suppressed"


@dataclass(frozen=True, slots=True)
class PlaybackEnqueue:
    """One safe native Talker chunk admitted to ordered playback."""

    session_id: str
    incarnation: int
    utterance_id: str
    chunk_seq: int
    text: str
    audio: GeneratedAudio
    generation_id: str
    generation_epoch: int
    caused_by_work_id: str = ""
    attempt_id: str = ""
    input_seq_cutoff: int | None = None

    def __post_init__(self) -> None:
        if not self.session_id or not self.utterance_id or not self.generation_id:
            raise ValueError("playback enqueue identifiers must not be blank")
        if self.incarnation < 1 or self.generation_epoch < 0 or self.chunk_seq < 1:
            raise ValueError("invalid playback session/generation fence")
        if not isinstance(self.audio, GeneratedAudio):
            raise TypeError("audio must be one native Talker GeneratedAudio chunk")
        if self.caused_by_work_id and not self.attempt_id:
            raise ValueError("backend playback requires attempt_id")
        if self.attempt_id and not self.caused_by_work_id:
            raise ValueError("attempt_id is only valid for backend playback")


@runtime_checkable
class PlaybackPort(Protocol):
    """Ordered sink for native VenusOmni Talker audio chunks."""

    async def enqueue(self, request: PlaybackEnqueue) -> None: ...


class FeedbackSuperseded(RuntimeError):
    """Safe to poll again: the queued progress was superseded before prefill."""


@dataclass(frozen=True, slots=True)
class BackendTurn:
    """One backend prefill attempt currently associated with model output."""

    work_id: str
    attempt_number: int
    attempt_id: str
    utterance_id: str
    generation_id: str
    generation_epoch: int
    feedback_id: str = ""


@dataclass(frozen=True, slots=True)
class ProcessedOutput:
    """Harness-safe projection of one serving output step."""

    output: ModelOutputStep
    model_step: ModelStep
    utterance_id: str
    caused_by_work_id: str
    audio_disposition: AudioDisposition
    tail: str = ""


@dataclass(slots=True)
class _GenerationState:
    generation_id: str
    generation_epoch: int
    utterance_id: str
    caused_by_work_id: str = ""
    attempt_id: str = ""
    feedback_id: str = ""
    last_step_seq: int = 0
    last_audio_chunk_seq: int = 0
    cumulative_ids: tuple[int, ...] = ()
    suppress_remaining_audio: bool = False


@dataclass(slots=True)
class _PlaybackState:
    utterance_id: str
    generation_id: str
    generation_epoch: int
    caused_by_work_id: str = ""
    attempt_id: str = ""
    total_chunks: int = 0
    played_chunks: int = 0
    generation_finished: bool = False

    @property
    def complete(self) -> bool:
        return self.generation_finished and self.played_chunks >= self.total_chunks

    def validate_ack(self, cumulative_played_chunks: int) -> None:
        if cumulative_played_chunks < self.played_chunks:
            raise ValueError(
                "playback acknowledgement must be cumulative and monotonic"
            )
        if cumulative_played_chunks > self.total_chunks:
            raise ValueError("playback acknowledgement exceeds queued Talker chunks")


@dataclass(slots=True)
class _BackendDelivery:
    injection: BackendInjection
    attempt_number: int
    attempt_id: str
    utterance_id: str
    generation_id: str
    generation_epoch: int
    generation_finished: bool = False
    last_activity: float = field(default_factory=time.monotonic)

    def public(self) -> BackendTurn:
        return BackendTurn(
            work_id=self.injection.work_id,
            feedback_id=self.injection.feedback_id,
            attempt_number=self.attempt_number,
            attempt_id=self.attempt_id,
            utterance_id=self.utterance_id,
            generation_id=self.generation_id,
            generation_epoch=self.generation_epoch,
        )


@dataclass(slots=True)
class _PendingPrefill:
    injection: BackendInjection
    attempt_number: int
    attempt_id: str
    utterance_id: str
    request: PrefillAppend

    @classmethod
    def create(
        cls,
        opened: SessionOpened,
        injection: BackendInjection,
        attempt_number: int,
        unique: str,
    ) -> _PendingPrefill:
        attempt_id = f"{injection.feedback_id}:attempt:{attempt_number}:{unique}"
        request = PrefillAppend(
            session_id=opened.session_id,
            incarnation=opened.incarnation,
            work_id=injection.work_id,
            attempt_id=attempt_id,
            text_list=(injection.text,),
        )
        return cls(
            injection=injection,
            attempt_number=attempt_number,
            attempt_id=attempt_id,
            utterance_id=f"backend:{attempt_id}",
            request=request,
        )

    def activate(
        self, applied: PrefillApplied
    ) -> tuple[_GenerationState, _PlaybackState, _BackendDelivery]:
        """Bind every ledger to the same acknowledged generation and attempt."""
        generation = _GenerationState(
            generation_id=applied.generation_id,
            generation_epoch=applied.generation_epoch,
            utterance_id=self.utterance_id,
            caused_by_work_id=self.injection.work_id,
            attempt_id=self.attempt_id,
            feedback_id=self.injection.feedback_id,
        )
        playback = _PlaybackState(
            utterance_id=self.utterance_id,
            generation_id=applied.generation_id,
            generation_epoch=applied.generation_epoch,
            caused_by_work_id=self.injection.work_id,
            attempt_id=self.attempt_id,
        )
        delivery = _BackendDelivery(
            injection=self.injection,
            attempt_number=self.attempt_number,
            attempt_id=self.attempt_id,
            utterance_id=self.utterance_id,
            generation_id=applied.generation_id,
            generation_epoch=applied.generation_epoch,
        )
        return generation, playback, delivery


@dataclass(frozen=True, slots=True)
class _CollectorFailure:
    error: BaseException


@dataclass(frozen=True, slots=True)
class _HostClosed:
    pass


def _audio_format(mime_type: str) -> AudioFormat:
    normalized = mime_type.lower().strip()
    if normalized in {"audio/pcm", "audio/pcm16", "audio/s16le"}:
        return AudioFormat.PCM_S16LE
    if normalized in {"audio/wav", "audio/x-wav", "audio/wave"}:
        return AudioFormat.WAV
    raise ValueError(f"unsupported VenusOmni audio mime_type: {mime_type}")
