"""Public registration API. User code only supplies an annotated function and its result."""

from __future__ import annotations

import asyncio
import inspect
from contextvars import ContextVar
from typing import get_type_hints

from .speech import field_rule
from .registry import Fact, Parameter, Tool, ToolRegistry


_call_language = ContextVar("tool_call_language", default=None)


def tool_language(default="zh"):
    """Read the current call's language without adding a model-visible parameter."""
    return _call_language.get() or default


class Traces:
    """Registration is local code. An open session always gets a frozen copy."""

    def __init__(self, *, prompt_language=None):
        self._prompt_language = prompt_language
        self._tools: dict[str, Tool] = {}

    def trace(
        self,
        func=None,
        *,
        name=None,
        description=None,
        parameters=None,
        timeout_s=8.0,
        read_only=True,
        answers_task=None,
        related_to=None,
        dispatch_hint="",
        speak_fields=None,
        speech=None,
        pa_description="",
        pa_parameters=None,
        pa_instruction="",
        pa_example="",
    ):
        """Bind a read-only function and derive its input schema from its signature.

        For web tools, speak_fields names the ordered scalar values a provider
        may see. Use a SpeechRule instead for structured results like calendars.
        Legacy pa_instruction and pa_example metadata are accepted for compatibility.
        The PA prompt uses only the registered tool schemas and assistant name.
        """

        def register(fn):
            if any(
                inspect.iscoroutinefunction(rule) for rule in (answers_task, related_to)
            ):
                raise TypeError("matching rules must be synchronous")
            if speak_fields is not None and speech is not None:
                raise ValueError("choose speak_fields or a custom speech rule")
            rule = field_rule(speak_fields) if speak_fields is not None else speech
            pa_fields = dict(pa_parameters or {})
            signature = inspect.signature(fn)
            hints = get_type_hints(fn)
            descriptions = dict(parameters or {})
            fields = []
            for p in signature.parameters.values():
                if p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
                    raise ValueError("traces must accept named arguments")
                kind = {str: "str", int: "int", float: "num", bool: "bool"}.get(
                    hints.get(p.name)
                )
                if kind is None:
                    raise TypeError(f"annotate {p.name} with str, int, float or bool")
                fields.append(
                    Parameter(
                        p.name,
                        kind,
                        descriptions.pop(p.name, ""),
                        required=p.default is p.empty,
                        pa_description=pa_fields.pop(p.name, ""),
                    )
                )
            if descriptions or pa_fields:
                raise ValueError("unknown parameter in tool description")

            async def execute(args, language):
                # The immutable catalogue can serve concurrent sessions in different languages.
                token = _call_language.set(language)
                try:
                    if inspect.iscoroutinefunction(fn):
                        result = await fn(**args)
                    else:
                        result = await asyncio.to_thread(fn, **args)
                finally:
                    _call_language.reset(token)
                if isinstance(result, str):
                    return Fact(result)
                if isinstance(result, dict):
                    # Reserve the original envelope, preserving other business keys.
                    if result.keys() <= {"text", "data"} and isinstance(
                        result.get("text"), str
                    ):
                        return Fact(result["text"], result.get("data", {}))
                    return Fact("", result)
                if isinstance(result, Fact):
                    return result
                raise TypeError("a trace must return a data object, text or Fact")

            key = name or fn.__name__
            doc = description or inspect.getdoc(fn) or key.replace("_", " ")
            tool = Tool(
                key,
                doc,
                tuple(fields),
                execute,
                timeout_s,
                read_only,
                answers_task,
                related_to,
                dispatch_hint,
                speech=rule,
                pa_description=pa_description,
                pa_instruction=pa_instruction,
                pa_example=pa_example,
            )
            ToolRegistry(
                (*self._tools.values(), tool)
            )  # validate before mutating the catalogue
            self._tools[key] = tool
            return fn

        return register if func is None else register(func)

    def registry(self, *, ask_backend=False, allow=None):
        """Only expose explicitly enabled names when an allowlist is provided."""
        frozen = ToolRegistry(self._tools.values(), ask_backend=ask_backend,
                              prompt_language=self._prompt_language)
        return frozen.restrict(ask_backend=ask_backend, allow=allow)
