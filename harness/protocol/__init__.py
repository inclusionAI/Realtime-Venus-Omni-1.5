"""Realtime-Venus Harness protocol for 500 ms chunks. The dispatcher needs no model weights."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import replace
from uuid import uuid4

from harness.core.bridge.runtime import VenusOmniAgentHarness
from harness.core.contracts.config import HarnessConfig
from harness.core.contracts.models import DelegateOperation
from harness.core.jobs.feedback import FeedbackConfig

from .session import BackendInput, OmniSession, Output
from harness.tools.registry import Fact, ToolError, ToolRegistry
from harness.tools.traces import Traces

__all__ = [
    "BackendInput",
    "Fact",
    "OmniSession",
    "Output",
    "ToolError",
    "ToolRegistry",
    "Traces",
    "open_omni",
]


@asynccontextmanager
async def open_omni(
    traces: Traces | ToolRegistry | None = None,
    tokenizer=None,
    *,
    config_path=None,
    session_id=None,
    owner=None,
    language=None,
    allow=None,
    data_file=None,
    direct_general=False,
    polish_tools=False,
    share_frames=None,
):
    """Bind a frozen catalogue. Direct-only sessions need no credentials or workspace.

    Omit traces to use the two built-in daily tools. Pass an explicit Traces()
    for an empty catalogue. Use daily_tools() to add your own functions.

    The caller manages any owner it supplies. Pass a configuration path to
    enable task execution. Client events cannot set either option.
    Explicit language overrides the file for this session only. An injected
    owner supplies its own feedback language.
    direct_general routes native ask_backend tasks to General without a model
    router. polish_tools requires an explicit General backend and turns
    structured tool results into spoken text before feedback is injected.
    Direct General requires explicit share_frames=True for visual input.
    Planner hosts retain their prior frame handling unless they opt out.
    """
    if tokenizer is None:
        raise TypeError("pass the Omni tokenizer with open_omni(tokenizer=...)")
    if traces is not None and data_file is not None:
        raise ValueError("pass data_file to daily_tools() when specifying traces")
    if owner is not None and config_path is not None:
        raise ValueError("use an existing owner or a configuration path")
    if type(direct_general) is not bool:
        raise TypeError("direct_general must be a boolean")
    if share_frames is None:
        share_frames = not direct_general
    if type(share_frames) is not bool:
        raise TypeError("share_frames must be a boolean")
    if type(polish_tools) is not bool or (polish_tools and not direct_general):
        raise ValueError("structured tool feedback requires direct_general=True")
    owned = owner is None
    enabled = owner is not None and (
        owner.execution_backend.has_explicit_general if direct_general
        else owner.execution_backend.has_planner
    )
    if config_path is not None:
        from harness.core.factory import build_harness
        from harness.config.settings import load_setup

        setup = load_setup(config_path, language=language)
        if not direct_general:
            setup.routing = replace(setup.routing, mode="auto")
        language = setup.language
        check = setup.check(agent_only=direct_general)
        if check["ok"]:
            owner = build_harness(setup, direct_general=direct_general)
            enabled = True
        else:
            logging.getLogger(__name__).warning(
                "ask_backend disabled: %s", ", ".join(check["problems"])
            )
    if owner is None:
        owner = VenusOmniAgentHarness(
            None,
            config=HarnessConfig(language="zh" if language is None else language),
            feedback_config=FeedbackConfig(journal_path=":memory:"),
        )
    try:
        if polish_tools and not enabled:
            raise ValueError("structured tool feedback requires a selected provider")
        if traces is None:
            from harness.tools.daily.queries import daily_tools

            traces = daily_tools(
                language=owner.config.language.value, data_file=data_file, structured=polish_tools
            )
        answer = owner.config.capabilities[DelegateOperation.ANSWER]
        if not answer.enabled or (
            answer.workspace_required and not owner.config.workspace.root
        ):
            registry = ToolRegistry()
        elif isinstance(traces, ToolRegistry):
            registry = traces.restrict(ask_backend=enabled, allow=allow)
        else:
            registry = traces.registry(ask_backend=enabled, allow=allow)
        sid = session_id or str(uuid4())
        session = OmniSession(owner, sid, tokenizer, registry,
                              direct_general=direct_general, polish_tools=polish_tools,
                              share_frames=share_frames)
        await owner.delegate_harness.open_session(sid)
        async with session:
            yield session
    finally:
        if owned:
            await owner.aclose()
