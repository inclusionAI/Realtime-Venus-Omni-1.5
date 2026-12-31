"""Service-owned, read-only bindings for the 500 ms Realtime-Venus-Omni-1.5 model."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType
from typing import Any

from harness.core.contracts.skills import validate_routing_arguments
from harness.tools.speech import SpeechRule


@dataclass(frozen=True)
class Fact:
    """Tool evidence and optional wording. Empty text delegates wording to the host."""

    text: str
    data: dict[str, Any] = field(default_factory=dict)


class ToolError(Exception):
    """An expected, safe-to-report failure from a trusted adapter."""


class UnavailableTool(ValueError):
    """The name isn't in the session's effective allowlist."""


@dataclass(frozen=True)
class Parameter:
    name: str
    kind: str
    description: str
    required: bool = True
    pa_description: str = ""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: tuple[Parameter, ...]
    execute: Callable[[dict, str], Awaitable[Fact]]
    timeout_s: float = 8.0
    read_only: bool = True
    # Optional explicit equivalence rule, never an LLM-based guess.
    answers_task: Callable[[dict, str], bool] | None = None
    # For mixed turns, sharing facts with a backend is an explicit service decision.
    related_to: Callable[[dict, str], bool] | None = None
    dispatch_hint: str = ""
    speech: SpeechRule | None = None
    pa_description: str = ""
    pa_instruction: str = ""
    pa_example: str = ""


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict


_TYPES = {"str": "string", "num": "number", "int": "integer", "bool": "boolean"}
_NAME = re.compile(r"[A-Za-z_][\w.-]{0,95}", re.ASCII)
_CONTROL = re.compile(r"<(?:\|[^<>]{0,120}\||/?[\w.-]+)>|[\x00-\x08\x0b\x0c\x0e-\x1f]")
_ASK = Parameter(
    "task", "str", "A self-contained task with the goal, context and constraints."
)


def _object(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("duplicate key")
        obj[k] = v
    return obj


def _finite(s):
    n = float(s)
    if not math.isfinite(n):
        raise ValueError("non-finite number")
    return n


def _decode(text):
    return json.loads(
        text, object_pairs_hook=_object, parse_float=_finite, parse_constant=_finite
    )


def safe_text(value: str) -> str:
    """Remove control tokens, including tokens assembled by stripping other tags."""
    # Strip delimiters too, so unrecognised tokens and split tags cannot be formed.
    return " ".join(
        _CONTROL.sub(" ", value).replace("<", "‹").replace(">", "›").split()
    )


@dataclass(frozen=True, slots=True, init=False, eq=False)
class ToolRegistry:
    """One immutable allowlist for both the trained prompt and the dispatcher."""

    tools: Mapping[str, Tool]
    ask_backend: bool
    prompt_language: str | None

    def __init__(
        self,
        tools: Iterable[Tool] = (),
        *,
        ask_backend: bool = False,
        prompt_language=None,
    ):
        if prompt_language not in (None, "zh", "en"):
            raise ValueError("prompt_language must be zh or en")
        if type(ask_backend) is not bool:
            raise TypeError("ask_backend must be boolean")
        object.__setattr__(self, "prompt_language", prompt_language)
        entries = {}
        for tool in tools:
            if (
                not _NAME.fullmatch(tool.name)
                or tool.name == "ask_backend"
                or tool.name in entries
                or not callable(tool.execute)
                or not all(isinstance(value, str) for value in
                           (tool.pa_description, tool.pa_instruction, tool.pa_example))
                or (tool.speech is not None and not isinstance(tool.speech, SpeechRule))
                or not isinstance(tool.description, str)
                or not safe_text(tool.description)
                or not isinstance(tool.dispatch_hint, str)
                or len(tool.dispatch_hint) > 350
                or any(
                    rule is not None and not callable(rule)
                    for rule in (tool.answers_task, tool.related_to)
                )
                or tool.read_only is not True
                or not 0 < tool.timeout_s <= 300
            ):
                raise ValueError(f"invalid or non-read-only tool: {tool.name}")
            if len({p.name for p in tool.parameters}) != len(tool.parameters) or any(
                not _NAME.fullmatch(p.name) or p.kind not in _TYPES
                or not isinstance(p.description, str) or not isinstance(p.pa_description, str)
                for p in tool.parameters
            ):
                raise ValueError("invalid tool parameters")
            entries[tool.name] = tool
        object.__setattr__(self, "tools", MappingProxyType(entries))
        object.__setattr__(self, "ask_backend", ask_backend)

    @property
    def names(self):
        return tuple(self.tools) + (("ask_backend",) if self.ask_backend else ())

    def restrict(self, *, ask_backend, allow=None):
        """Filter a frozen registry without granting any new permissions."""
        if isinstance(allow, str):
            raise TypeError("allow must be a collection of registered names")
        names = set(self.names if allow is None else allow)
        if names.difference(self.tools, {"ask_backend"}):
            raise ValueError("unknown name in allowlist")
        if type(ask_backend) is not bool:
            raise TypeError("ask_backend must be boolean")
        enabled = self.ask_backend and ask_backend and "ask_backend" in names
        if enabled == self.ask_backend and names.issuperset(self.tools):
            return self
        return ToolRegistry(
            (tool for name, tool in self.tools.items() if name in names),
            ask_backend=enabled, prompt_language=self.prompt_language,
        )

    def schema(self, name):
        """Use the same parameter shape for presentation and dispatch."""
        if name not in self.names:
            raise UnavailableTool("not advertised")
        params = (_ASK,) if name == "ask_backend" else self.tools[name].parameters
        properties = {}
        for p in params:
            if name == "ask_backend":
                field = {"type": _TYPES[p.kind], "minLength": 1,
                         "description": "完整的用户任务，保留已有对象和约束。"}
            else:
                field = {"type": _TYPES[p.kind], "description": p.pa_description or p.description}
            properties[p.name] = field
        return {"type": "object", "properties": properties,
                "required": [p.name for p in params if p.required], "additionalProperties": False}

    def definitions(self, agent):
        """Fresh PA function objects for the prompt, UI and socket handshake."""
        tools = []
        for name in self.names:
            if name == "ask_backend":
                if agent == "codex":
                    description = "委托本机 Codex 完成工作目录文件操作、代码、复杂任务或查询之前委托的进度。"
                else:
                    label = {"gemini": "Gemini API", "deepseek": "DeepSeek API"}[agent]
                    description = f"委托 {label} 执行纯文本分析、写作或代码问答。"
            else:
                spec = self.tools[name]
                description = spec.pa_description or (spec.description + " " + spec.dispatch_hint).strip()
            tools.append({"name": name, "description": description, "parameters": self.schema(name)})
        return tools

    def system(self, language: str, today: date | None = None) -> str:
        # The model's protocol instructions can differ from the language of spoken feedback.
        en = (self.prompt_language or language) == "en"
        lines = []
        for name in self.names:
            if name == "ask_backend":
                description = (
                    "Delegate a task requiring backend assistance."
                    if en
                    else "委托后台完成需要协助的任务"
                )
                params = (
                    (_ASK,)
                    if en
                    else (Parameter("task", "str", "完整描述任务目标、所需资料和约束"),)
                )
            else:
                spec = self.tools[name]
                description, params = spec.description, spec.parameters
            lines.append(f"{name} — {safe_text(description)}")
            if not params:
                lines.append("  No parameters." if en else "  无参数。")
            for p in params:
                required = "*" if p.required else ""
                hint = safe_text(p.description)
                lines.append(
                    f"  {p.name}{required}:{p.kind}" + (f" — {hint}" if hint else "")
                )
            lines.append("")
        if not lines:
            profile = (
                "You are a natural, direct, reliable assistant. Current instructions take precedence "
                "over long-term preferences, then persona defaults. Handle requests directly."
            )
            lines = ["No tools available."]
        else:
            profile = (
                "You are a natural, direct, reliable voice assistant. Current instructions take precedence "
                "over long-term preferences, then persona defaults. Use registered functions. "
                "Acknowledge once in 1–24 words before dispatch without claiming completion. "
                "Immediately dispatch each required tool after acknowledging. "
                "Multiple calls must share one goal. Report results only from backend feedback."
                if en
                else "你是自然、直接、可靠的语音助手。当前要求优先于长期偏好，长期偏好优先于默认人设。"
                "能直接回答就直接回答。使用已注册函数，优先调用具体工具。"
                "派发前用1至30个汉字确认受理一次，确认后立即发出调用，不提前声称完成。"
                "多个调用围绕同一目标，结果仅依据后台回传。"
            )
            if self.ask_backend:
                profile += (
                    " Delegate other tasks via ask_backend with all necessary context."
                    if en
                    else "需要后台协助时用 ask_backend，提供完整的任务说明。"
                )
            profile += (
                "\nAnswer casual conversation naturally. Do not guess or ask for tool arguments on greetings. "
                "If you say you will do something, you MUST emit a complete <delegate> call before ending the turn. "
                "Prefer a specific function."
                if en
                else '\n闲聊直接回应，无需主动询问工具参数。口头确认后必须紧接 <delegate>{"name":"函数名","arguments":{"参数名":"参数值"}}</delegate>，每个调用单独一组，所有调用结束后才能结束这一轮。'
            )
            # Derive instructions from the *filtered* catalogue, never from disabled tools.
            guidance = [
                safe_text(t.dispatch_hint)
                for t in self.tools.values()
                if t.dispatch_hint
            ]
            if guidance:
                profile += "\n" + " ".join(guidance)
            if today is not None:
                profile += f"\nToday: {today}"
        return (
            "Streaming Omni Conversation.\nStreaming unit duration: 500 ms.\n"
            "<assistant_profile>\n"
            + profile
            + "\n</assistant_profile>\n<tools>\n"
            + "\n".join(lines).rstrip()
            + "\n</tools>"
        )

    def parse(self, payload: str) -> Call:
        """Accept one closed native function, never a guessed natural-language task."""
        if len(payload) > 4096:
            raise ValueError("oversized call")
        try:
            obj = _decode(payload)
            if not isinstance(obj, dict) or set(obj) != {"name", "arguments"}:
                raise ValueError("invalid call")
            name, args = obj["name"], obj["arguments"]
            if not isinstance(name, str) or not _NAME.fullmatch(name):
                raise ValueError("invalid name")
            if name not in self.names:
                raise UnavailableTool("not advertised")
            if isinstance(args, str):
                args = _decode(args)
            validate_routing_arguments(args, self.schema(name))
            for k, v in args.items():
                if isinstance(v, (int, float)) and not math.isfinite(v):
                    raise ValueError("invalid number")
                if isinstance(v, str):
                    v.encode("utf-8", "strict")
                    if (
                        not v.strip()
                        or _CONTROL.search(v)
                        or "\ufffd" in v
                        or len(v) > 4000
                    ):
                        raise ValueError("invalid string")
                    args[k] = v.strip()
            return Call(name, args)
        except (TypeError, RecursionError, OverflowError) as exc:
            raise ValueError("invalid arguments") from exc
