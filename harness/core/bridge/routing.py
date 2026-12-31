"""Capability schemas, decision validation and session-scoped routing evidence."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.core.contracts.errors import BackendError
from harness.core.contracts.models import DelegateRequest
from harness.core.jobs.models import Work, WorkState
from harness.core.contracts.skills import validate_routing_arguments


@dataclass(frozen=True, slots=True)
class _ExecutionRoute:
    objective: str
    capability: str
    arguments: dict[str, Any]
    parent_work_id: str | None = None


def routing_contracts(
    skills: Iterable[dict[str, object]],
) -> list[dict[str, Any]]:
    """Create fresh contracts for every planner invocation."""
    return [
        {
            "name": "progress_query",
            "description": "只查询已有任务的进度、状态或是否完成；不继续执行或修改任务，不启动 Agent。",
            "arguments_schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["resolution"],
                "properties": {
                    "resolution": {
                        "type": "string",
                        "enum": ["matched", "ambiguous", "not_found"],
                    },
                    "target_work_id": {"type": "string"},
                },
            },
        },
        {
            "name": "multimodal",
            "description": "无需工具执行的普通问答、音视频或图片理解、总结和翻译，直接调用多模态模型。",
            "arguments_schema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
        {
            "name": "general",
            "description": "需要多步推理、检索、文件分析、代码或工具执行并验证结果的任务；支持文字及图片证据。",
            "arguments_schema": {
                "type": "object",
                "properties": {
                    "input_mode": {
                        "type": "string",
                        "enum": ["text", "text_multimodal"],
                    }
                },
                "required": ["input_mode"],
                "additionalProperties": True,
            },
        },
        *skills,
    ]


def validated_arguments(
    decision: dict[str, Any],
    capabilities: list[dict[str, Any]],
    backend: str,
) -> tuple[str, dict[str, Any]]:
    capability = decision.get("capability")
    arguments = decision.get("arguments", {})
    contracts = {str(item["name"]): item for item in capabilities}
    if capability not in contracts:
        raise BackendError(
            backend, "capability router returned an unregistered capability"
        )
    if not isinstance(arguments, dict):
        raise BackendError(
            backend, "capability router arguments must be an object"
        )
    schema = contracts[capability]["arguments_schema"]
    if not isinstance(schema, dict):
        raise BackendError(backend, "capability routing schema must be an object")
    try:
        validate_routing_arguments(arguments, schema)
    except (TypeError, ValueError) as exc:
        raise BackendError(
            backend, f"invalid arguments for {capability}: {exc}"
        ) from exc
    return capability, arguments


def progress_resolution(
    objective: str,
    candidates: list[dict[str, str]],
) -> dict[str, str]:
    """Direct General queries use the latest target only when unambiguous."""
    targets = [item for item in candidates if item["capability"] == "general"]
    if not targets:
        return {"resolution": "not_found"}
    if len(targets) == 1 or any(
        key in objective.lower() for key in ("刚刚", "刚才", "上一", "last", "previous")
    ):
        return {"resolution": "matched", "target_work_id": targets[0]["work_id"]}
    return {"resolution": "ambiguous"}


def progress_targets(
    request: DelegateRequest, works: Iterable[Work], retired: set[str]
) -> list[dict[str, str]]:
    return [
        {
            "work_id": w.work_id,
            "objective": w.objective[:500],
            "state": str(w.state),
            "capability": w.capability,
        }
        for w in reversed(tuple(works))
        if w.session_id == request.session_id
        and w.work_id != request.work_id
        and w.capability != "progress_query"
        and w.work_id not in retired
    ][:20]


def general_history(
    request: DelegateRequest, works: Iterable[Work], retired: set[str]
) -> list[dict[str, Any]]:
    """Bounded same-session lineage heads; no unrelated history in the Router."""
    heads = {}
    for work in works:
        if (
            work.session_id == request.session_id
            and work.capability == "general"
            and work.work_id not in retired
        ):
            # A failed/cancelled head also hides older successful revisions: its
            # workspace may already contain partial changes.
            heads[work.lineage_id or work.work_id] = work
    items = []
    for work in reversed(tuple(heads.values())):
        if work.work_id == request.work_id or work.state not in {
            WorkState.RUNNING,
            WorkState.COMPLETED,
            WorkState.DELIVERING,
            WorkState.DELIVERED,
        }:
            continue
        result = work.result or {}
        if result.get("incomplete_reason"):
            # No agent thread was started for unsupported or unauthorized inputs.
            continue
        items.append(
            {
                "work_id": work.work_id,
                "lineage_id": work.lineage_id or work.work_id,
                "objective": work.objective[:500],
                "state": str(work.state),
                "result_summary": str(result.get("full_result", ""))[:1000],
                "artifacts": [
                    Path(a["path"]).name for a in result.get("artifacts", [])[:8]
                ],
            }
        )
        if len(items) >= 8:
            break
    return items


def _evidence_summary(request: DelegateRequest) -> dict[str, Any]:
    snapshot = request.snapshot
    return {
        "snapshot_id": snapshot.snapshot_id,
        "cutoff_ms": snapshot.cutoff_ms,
        "window_start_ms": snapshot.window_start_ms,
        "audio_chunks": len(snapshot.audio_chunks),
        "video_segments": len(snapshot.video_segments),
        "video_frames": len(snapshot.video_frames),
        "input_files": [
            {"name": f.name, "mime_type": f.mime_type} for f in snapshot.input_files
        ],
        "visual_frame_times_ms": [f.captured_at_ms for f in snapshot.video_frames],
        "played_tts_text": snapshot.played_tts_text,
    }


def _session_summary(request: DelegateRequest) -> dict[str, Any]:
    return {
        "session_id": request.session_id,
        "work_id": request.work_id,
        "snapshot_id": request.snapshot.snapshot_id,
        "identity": request.identity,
        "language": request.language,
    }
