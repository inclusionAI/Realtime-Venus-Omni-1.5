"""Text-only General executor. No shell, workspace, media or tool execution."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import re

import httpx

from harness._timeout import timeout
from harness.core.contracts.errors import BackendError
from harness.agents.llm.gemini import OFFICIAL_API

from .config import GeneralAgentConfig
from .contracts import AgentEvent, AgentRequest, AgentResult, EventSink

_DEEPSEEK = "https://api.deepseek.com/chat/completions"
_LIMIT = 2 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class APIProfile:
    provider: str
    model: str
    api_key: str = field(repr=False)

    def __post_init__(self):
        if self.provider not in ("gemini", "deepseek"):
            raise ValueError("unsupported API provider")
        if (not isinstance(self.model, str)
                or not re.fullmatch(self.provider + r"-[a-zA-Z0-9][a-zA-Z0-9._-]{0,126}", self.model)
                or ".." in self.model):
            raise ValueError("invalid model name")
        if not isinstance(self.api_key, str) or not re.fullmatch(r"[!-~]{1,4096}", self.api_key):
            raise ValueError("invalid API key")


def _answer(provider, data):
    if provider == "gemini":
        reply = data["candidates"][0]
        if reply["finishReason"] != "STOP":
            raise ValueError("incomplete Gemini response")
        text = "".join(
            part["text"] for part in reply["content"]["parts"]
            if not part.get("thought") and isinstance(part.get("text"), str)
        )
    else:
        reply = data["choices"][0]
        if reply["finish_reason"] != "stop":
            raise ValueError("incomplete DeepSeek response")
        text = reply["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty text response")
    return text.strip()


class TextAPIAgent:
    """A single provider per session. Only an explicit continuation carries prior text."""

    text_only = True

    def __init__(self, profile: APIProfile, *, transport=None):
        self._profile = profile
        self.provider_name = profile.provider
        self._transport = transport
        self._history = {}
        self._tasks = set()
        self._closed = False

    async def _ask(self, task, language, previous):
        profile = self._profile
        system = (
            "You answer text requests for a voice assistant. Answer briefly in "
            + ("English" if language == "en" else "Chinese")
            + ". You have no tools, internet access, files, microphone or camera. "
              "Never claim to have performed external actions or obtained live data. "
              "State limitations where applicable. Return plain text for speech."
        )
        turns = [("user", task)]
        if previous:
            turns = [("user", previous[0]), ("assistant", previous[1]), *turns]
        if profile.provider == "gemini":
            url = f"{OFFICIAL_API}/{profile.model}:generateContent"
            headers = {"x-goog-api-key": profile.api_key}
            body = {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [
                    {"role": "model" if role == "assistant" else "user",
                     "parts": [{"text": text}]} for role, text in turns
                ],
            }
        else:
            url = _DEEPSEEK
            headers = {"Authorization": "Bearer " + profile.api_key}
            body = {"model": profile.model, "stream": False, "messages": [
                {"role": role, "content": text} for role, text in [("system", system), *turns]
            ]}
        try:
            async with httpx.AsyncClient(
                timeout=60, trust_env=False, follow_redirects=False, transport=self._transport,
            ) as client:
                async with client.stream("POST", url, headers=headers, json=body) as response:
                    if not response.is_success:
                        raise BackendError(profile.provider, "model service rejected request",
                                           response.status_code)
                    raw = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(raw) + len(chunk) > _LIMIT:
                            raise ValueError("oversize response")
                        raw.extend(chunk)
            text = _answer(profile.provider, json.loads(raw))
            if profile.api_key in text:
                raise ValueError("credential echoed")
            text.encode("utf-8", "strict")
            return text[:3000]
        except BackendError:
            raise
        except httpx.TimeoutException:
            raise asyncio.TimeoutError("model service timed out") from None
        except Exception:
            # Work records and exception logs must never include raw HTTP objects.
            raise BackendError(profile.provider, "model service returned no usable answer") from None

    async def polish_text(self, prompt: str, language: str) -> str:
        """Single stateless request. Never read or update a General conversation."""
        if self._closed:
            raise RuntimeError("closed API agent")
        current = asyncio.current_task()
        self._tasks.add(current)
        try:
            return await self._ask(prompt, language, None)
        finally:
            self._tasks.discard(current)

    async def run(self, request: AgentRequest, emit: EventSink) -> AgentResult:
        identity = (request.session_id, request.work_id)
        if self._closed or identity in self._history:
            raise ValueError("closed or duplicate API work")
        current = asyncio.current_task()
        self._tasks.add(current)
        result = asyncio.get_running_loop().create_future()
        self._history[identity] = result
        language = request.context.get("language", "zh")
        try:
            await emit(AgentEvent(*identity, "running"))
            if request.inputs or request.images or request.context.get("visual_requested"):
                message = ("This API only accepts text. It cannot access files or images." if language == "en"
                           else "当前 API 只支持文本，无法查看文件或画面。")
                return AgentResult("partial", message)
            async with timeout(90):
                previous = None
                if request.parent_work_id:
                    parent = self._history.get((identity[0], request.parent_work_id))
                    if parent is None or parent is result or not (previous := await asyncio.shield(parent)):
                        raise ValueError("continuation unavailable")
                text = await self._ask(request.objective, language, previous)
            result.set_result((request.objective, text))
            await emit(AgentEvent(*identity, "completed"))
            return AgentResult("completed", text)
        finally:
            if not result.done():
                result.set_result(None)
            self._tasks.discard(current)

    async def read_progress(self, session_id, work_id):
        return {"status": "running", "items": []}

    def forget_session(self, session_id):
        for key in list(self._history):
            if key[0] == session_id:
                del self._history[key]

    async def aclose(self):
        self._closed = True
        pending = tuple(t for t in self._tasks if t is not asyncio.current_task())
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        self._history.clear()


def create_api_owner(profile: APIProfile, *, transport=None, language="zh"):
    """Build a caller-owned in-memory runtime. Optional transport for offline tests."""
    from harness.core.bridge.runtime import VenusOmniAgentHarness
    from harness.core.contracts.config import DelegateConfig, HarnessConfig
    from harness.core.jobs.feedback import FeedbackConfig

    if not isinstance(profile, APIProfile):
        raise TypeError("expected APIProfile")
    return VenusOmniAgentHarness(
        None, general_agent=TextAPIAgent(profile, transport=transport),
        general_config=GeneralAgentConfig(model=profile.model, sandbox="read-only"),
        feedback_config=FeedbackConfig(journal_path=":memory:"),
        config=HarnessConfig(language=language,
                             delegate=DelegateConfig(request_timeout_s=90, result_ttl_ms=180000)),
    )
