"""VenusOmni delegate execution backed by direct media or agent planning.

This module deliberately sits below the frontend protocol boundary.  It knows
about closed ``DelegateRequest`` objects, but has no dependency on any frontend
transport implementation.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from harness.agents import AgentRequest, AgentResult, CodexAgentProvider, GeneralAgentConfig
from harness.agents.vision import constrain_visual_result, prepare_visual
from harness.core.contracts.backend import DelegateBackend
from harness.core.contracts.errors import ApiNotConfiguredError, BackendError
from harness.core.contracts.models import (
    BackendResponse,
    DelegateCandidate,
    DelegateRelation,
    DelegateRequest,
    DelegateResult,
    PreparedContext,
    RoutingDecision,
)
from harness.core.jobs.faults import classify_fault
from harness.core.jobs.feedback import (
    FeedbackConfig,
    WorkFeedbackController,
    WorkJournal,
)
from harness.core.jobs.manager import WorkManager
from harness.core.jobs.messages import local_text, polish_error
from harness.core.jobs.models import Work, WorkState
from harness.core.jobs.progress import ProgressReporter
from harness.core.storage.private_files import private_input

from .routing import (
    _ExecutionRoute,
    _evidence_summary,
    _session_summary,
    general_history,
    progress_resolution,
    progress_targets,
    routing_contracts,
    validated_arguments,
)

if TYPE_CHECKING:
    from harness.agents.llm.planner import PlannerLike
    from harness.core.contracts.skills import SkillRegistry


class AgentDelegateBackend(DelegateBackend):
    """Add queued agent work to a direct multimodal delegate backend.

    General mode dispatches locally without a routing model call. Auto mode
    classifies a delegate once before choosing direct execution, General, or a Skill.

    Work is registered at acceptance, before dispatch admission. Direct callers
    of execute receive the same lifecycle through the lazy registration seam.
    """

    name = "agent_delegate"
    _CANCELLABLE_STATES = frozenset({WorkState.QUEUED, WorkState.RUNNING})

    @property
    def has_planner(self) -> bool:
        return self._planner is not None

    @property
    def has_explicit_general(self) -> bool:
        return self._explicit_general

    @property
    def general_text_only(self) -> bool:
        return getattr(self._general, "text_only", False) is True

    @property
    def skill_manifests(self):
        return self._skills.manifests

    def __init__(
        self,
        direct_backend: DelegateBackend,
        planner: PlannerLike | None = None,
        skills: SkillRegistry | None = None,
        work_manager: WorkManager | None = None,
        general_agent=None,
        general_config: GeneralAgentConfig | None = None,
        feedback_config: FeedbackConfig | None = None,
    ) -> None:
        if skills is None:
            # Keep Skill loading lazy so importing this frontend-neutral module
            # does not initialize an unrelated frontend transport.
            from harness.core.contracts.skills import SkillRegistry

            skills = SkillRegistry()
        self._direct_backend = direct_backend
        self._planner = planner
        self._explicit_general = general_agent is not None
        self._general_config = general_config or (
            general_agent.config if isinstance(general_agent, CodexAgentProvider)
            else GeneralAgentConfig.from_env()
        )
        self._general = general_agent or CodexAgentProvider(self._general_config)
        self._skills = skills
        self._works = work_manager or WorkManager()
        self._state_lock = asyncio.Lock()
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._retired_history: set[str] = set()
        self._feedback_routes = {}
        feedback_config = feedback_config or FeedbackConfig.from_env()
        self._general_config = replace(
            self._general_config,
            queue_timeout_s=feedback_config.queue_timeout_s,
        )
        if isinstance(self._general, CodexAgentProvider):
            self._general.config = self._general_config
        self.journal = WorkJournal(
            feedback_config.journal_path
            or str(Path(self._general_config.workspace) / "work-state.sqlite")
        )
        self.feedback = WorkFeedbackController(
            self._works, feedback_config, self.journal
        )
        self.progress_reporter = ProgressReporter(self)
        self.feedback.reporter = self.progress_reporter
        if planner is None:
            self.feedback.health["routing"] = {
                "status": "unavailable",
                "code": "NOT_CONFIGURED",
            }

    def refresh_backend_health(self):
        for name, backend in (
            ("routing", self._planner),
            ("multimodal", self._direct_backend),
        ):
            status, code = "unknown", ""
            if (
                backend is None
                or type(getattr(backend, "_backend", None)).__name__
                == "UnavailablePlannerBackend"
            ):
                status, code = "unavailable", "NOT_CONFIGURED"
            else:
                cfg = getattr(backend, "_config", None)
                key_reader = getattr(cfg, "api_key", None)
                if (
                    callable(key_reader)
                    and getattr(cfg, "require_api_key", True)
                    and not key_reader()
                ):
                    status, code = "unavailable", "NOT_CONFIGURED"
            if status != "unknown" or name not in self.feedback.health:
                self.feedback.health[name] = {"status": status, "code": code}
        return dict(self.feedback.health)

    def register_feedback_route(self, request, publish):
        self._feedback_routes[request.work_id] = (request, publish)

    def record_fault(self, work_id, exc):
        # Exception text and chained HTTP/CLI payloads can contain user data and keys.
        logging.getLogger("harness.bridge.execution").error(
            "Delegate failed work=%s type=%s", work_id, type(exc).__name__,
        )
        work = self._works.get(work_id)
        if work and not work.fault:
            fault = classify_fault(exc, work.phase, work.language)
            work.fault = fault.as_dict()
            work.error = fault.message
            work.execution_outcome = fault.certainty
            self.feedback.health[work.phase] = {
                "status": "unavailable",
                "code": fault.code,
            }
            self.feedback.changed(work)

    def polish_fallback(self, request, response, exc):
        work = self._works.require(request.work_id)
        work.delivery_error = classify_fault(exc, "polish", request.language).message
        self.feedback.health["polish"] = {
            "status": "unavailable",
            "code": classify_fault(exc, "polish", request.language).code,
        }
        self.feedback.changed(work)
        # Preserve the verified body/artifacts; spoken formatting remains local and bounded.
        return replace(
            response,
            text=polish_error(request.language),
            provider="harness-local",
            model="fallback",
        )

    async def _safe_call(self, work, operation):
        original_phase = work.phase
        for attempt in range(3):
            try:
                value = await asyncio.wait_for(
                    operation(), self.feedback.config.stage_timeout_s
                )
                work.fault = None
                work.phase = original_phase
                self.feedback.health[original_phase] = {"status": "available"}
                self.feedback.changed(work)
                return value
            except Exception as exc:
                fault = classify_fault(exc, original_phase, work.language)
                if not fault.retryable or attempt == 2:
                    work.fault = None
                    work.phase = original_phase
                    raise
                work.fault = fault.as_dict()
                work.phase = "retry_wait"
                self.feedback.changed(work)
                retry_after = getattr(
                    getattr(exc, "response", None), "headers", {}
                ).get("retry-after", "0")
                try:
                    delay = max(2**attempt, float(retry_after))
                except (TypeError, ValueError):
                    delay = 2**attempt
                if delay > self._general_config.control_timeout_s:
                    work.phase = original_phase
                    raise
                await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    @property
    def supported_operations(self) -> Any:
        """Preserve an operation declaration made by the direct backend."""

        return getattr(self._direct_backend, "supported_operations", None)

    @property
    def work_manager(self) -> WorkManager:
        return self._works

    async def plan(
        self,
        request: DelegateRequest,
        candidates: tuple[DelegateCandidate, ...],
    ) -> RoutingDecision:
        """Preserve wire policy without spending a second model-routing call."""

        del candidates
        return RoutingDecision(
            input_mode=request.input_mode,
            operation=request.operation,
            relation=DelegateRelation.INDEPENDENT,
            supersedes_work_id=None,
            provider=self.name,
            model="",
            latency_ms=0,
            requires_web_search=request.allow_web_search,
            policy_override="execution capability is routed by one model call",
        )

    async def execute(
        self,
        request: DelegateRequest,
        context: PreparedContext,
    ) -> BackendResponse:
        return await self.execute_scheduled(request, context, None)

    async def execute_scheduled(self, request, context, scheduler):
        work = self._works.get(request.work_id)
        if work is None:
            work = await self.accept_work(request)
        batch = request.tool_batch
        try:
            if batch is not None:
                # Individual tools own their admission leases. Never hold a second
                # lease while waiting for them (including at concurrency one).
                await self._start_work(work)
                work.phase = "tools"
                await batch.resolve(self._general)
                if not batch.needs_backend:
                    work.capability = "tools"
                    text = batch.message()
                    await self._record_work_output(
                        work,
                        {
                            "tool_calls": batch.records(),
                            "outcome": batch.outcome,
                            "full_result": text,
                        },
                    )
                    return BackendResponse(
                        text, "native_tools", "registry", 0, work_id=work.work_id,
                        raw_metadata={"capability": "tools"},
                    )
                work.phase = "routing"
            async with _admission(scheduler, self.feedback.config.queue_timeout_s):
                if batch is None:
                    await self._start_work(work)
                route = await self._safe_call(
                    work, lambda: self._route_execution(request)
                )
            async with self._state_lock:
                work.objective = route.objective
                work.capability = route.capability
                work.parent_work_id = route.parent_work_id
                work.lineage_id = (
                    self._works.require(route.parent_work_id).lineage_id
                    or route.parent_work_id
                    if route.parent_work_id
                    else work.work_id
                )

            if batch is not None and batch.observations:
                # Route the original task. Expose service data only to the selected executor.
                route = replace(route, objective=batch.with_evidence(route.objective))
            if route.capability == "progress_query":
                work.phase = "progress_query"
                target_id = route.arguments.get("target_work_id")
                target = self._works.get(target_id) if target_id else None
                if target is None:
                    text = await self.progress_reporter.clarify(
                        request,
                        route.arguments["resolution"],
                        self._progress_targets(request),
                    )
                else:
                    self.progress_reporter.claim_query(target)
                    text = await self.progress_reporter.query_text(request, target)
                    self.feedback._last[target.work_id] = time.monotonic()
                    self.feedback._poll_last[target.work_id] = time.monotonic()
                response = BackendResponse(
                    text=text,
                    provider="harness-progress",
                    model="read-only",
                    latency_ms=0,
                    work_id=request.work_id,
                    raw_metadata={"progress_query": True, "target_work_id": target_id},
                )
                payload = _response_payload(response)
            elif route.capability == "multimodal":
                work.phase = "multimodal"
                self.feedback.changed(work)
                async with _admission(scheduler, self.feedback.config.queue_timeout_s):
                    if self._direct_backend is None:
                        raise ApiNotConfiguredError("direct backend is not configured")
                    response = await self._safe_call(
                        work,
                        lambda: self._direct_backend.execute(
                            replace(request, query=route.objective, tool_batch=None),
                            context,
                        ),
                    )
                if not isinstance(response, BackendResponse):
                    raise BackendError(
                        self.name, "direct backend returned an invalid response"
                    )
                if not response.text.strip():
                    raise BackendError(
                        self.name, "direct backend returned an empty response"
                    )
                payload = _response_payload(response)
            elif route.capability == "general":
                started = time.perf_counter_ns()
                result, incomplete_reason = await self._run_general(request, route)
                payload = result.as_dict()
                if incomplete_reason:
                    payload["incomplete_reason"] = incomplete_reason
                if result.outcome == "failed":
                    await self._record_work_output(work, payload)
                    raise BackendError(self.name, f"General outcome: {result.outcome}")
                text = result.full_result
                if result.outcome == "partial":
                    missing = [item.strip() for item in result.unresolved if item.strip()]
                    if missing:
                        prefix = "\nUnresolved: " if request.language == "en" else "\n尚未完成："
                        text += prefix + "; ".join(missing)
                response = BackendResponse(
                    text=text,
                    provider=self._general.provider_name if self.general_text_only else "codex_agent",
                    model=self._general_config.model or "codex-configured",
                    latency_ms=int((time.perf_counter_ns() - started) // 1_000_000),
                    work_id=request.work_id,
                    raw_metadata={
                        "capability": "general",
                        "agent_result": payload,
                        "result_ttl_ms": int(self._general_config.result_ttl_s * 1000),
                    },
                )
            else:
                work.phase = "skill"
                self.feedback.changed(work)
                skill = self._skills.for_capability(route.capability)
                if skill is None:
                    raise BackendError(
                        self.name,
                        f"unregistered execution capability: {route.capability}",
                    )
                planner = self._require_planner()
                skill_arguments = dict(route.arguments)
                skill_arguments.setdefault("objective", route.objective)
                if batch is not None and batch.observations:
                    skill_arguments["objective"] = route.objective
                skill_arguments.setdefault("user_request", route.objective)
                started = time.perf_counter_ns()
                async with _admission(scheduler, self.feedback.config.queue_timeout_s):
                    import inspect

                    progress_kwargs = {}
                    if "report_progress" in inspect.signature(skill.plan).parameters:

                        async def report_progress(text, next_step="", kind="milestone"):
                            if not isinstance(text, str) or not 1 <= len(text) <= 800:
                                raise ValueError("invalid skill progress")
                            if (
                                kind not in {"milestone", "important", "correction"}
                                or not isinstance(next_step, str)
                                or len(next_step) > 500
                            ):
                                raise ValueError("invalid skill progress")
                            if work.state == WorkState.RUNNING:
                                work.progress = {
                                    "text": text,
                                    "next_step": next_step,
                                    "kind": kind,
                                    "source": "skill",
                                }
                                self.feedback.changed(work)

                        progress_kwargs["report_progress"] = report_progress
                    payload = await asyncio.wait_for(
                        skill.plan(
                            planner,
                            skill_arguments,
                            played_reply_context=(
                                [request.snapshot.played_tts_text]
                                if request.snapshot.played_tts_text
                                else []
                            ),
                            session_context={
                                **_session_summary(request),
                                **({"tool_facts": batch.skill_facts()} if batch is not None else {}),
                            },
                            **progress_kwargs,
                        ),
                        self.feedback.config.skill_timeout_s,
                    )
                response = _planned_response(
                    payload,
                    provider="agent_skill",
                    model=skill.name,
                    work_id=request.work_id,
                    started_ns=started,
                    capability=route.capability,
                )

            if batch is not None:
                payload = {**payload, "tool_calls": batch.records()}
                payload.setdefault("outcome", "completed")
                missing = batch.message(failures_only=True)
                if missing:
                    payload["outcome"] = "partial"
                    response = replace(response, text=missing + " " + response.text)
            await self._record_work_output(work, payload)
            return response
        except asyncio.CancelledError:
            await self._cancel_running_work(work)
            raise
        except Exception as exc:
            if batch is not None and batch.needs_backend and batch.observations:
                # A failed analysis cannot erase completed lookups or authorize a retry.
                message = (
                    "The backend task could not be completed."
                    if request.language == "en"
                    else "后台任务未完成。"
                )
                text = f"{message} {batch.message()}"
                records = batch.records(backend_failed=True)
                successes = any(obs.status == "ok" for obs in batch.observations)
                await self._record_work_output(
                    work,
                    {
                        "tool_calls": records,
                        "full_result": text,
                        "outcome": "partial" if successes else "failed",
                    },
                )
                return BackendResponse(
                    text, "native_tools", "registry", 0, work_id=work.work_id,
                    raw_metadata={"capability": "tools"},
                )
            await self._fail_work(work, exc, batch=batch)
            raise

    async def _run_general(self, request, route) -> tuple[AgentResult, str]:
        """Distinguish tasks blocked before execution from useful partial results."""
        batch = request.tool_batch
        visual_requested = route.arguments["input_mode"] == "text_multimodal"
        if (visual_requested and not self.general_text_only and batch is not None
                and batch.direct_general and not batch.share_frames):
            message = (
                "Frame sharing is off. Enable it for Codex before starting a new conversation."
                if request.language == "en"
                else "未授权向 Codex 共享画面。请在开启新对话前允许共享画面。"
            )
            return AgentResult("partial", message), "frame_consent_required"
        snapshot = request.snapshot
        inputs, pictures, visual = await asyncio.to_thread(
            prepare_visual,
            snapshot,
            "text" if self.general_text_only else route.arguments["input_mode"],
            self._general_config.vision,
        )
        if (visual_requested and not self.general_text_only and batch is not None
                and batch.direct_general and not pictures):
            message = (
                "No recent frame is available. Please show the scene and try again."
                if request.language == "en" else "没有可用的近期画面，请展示画面后再试。"
            )
            return AgentResult("partial", message), "frames_unavailable"
        result = await self._general.run(
            AgentRequest(
                request.session_id,
                request.work_id,
                route.objective,
                {
                    **_evidence_summary(request),
                    "cutoff_sequence": snapshot.cutoff_sequence,
                    "language": request.language,
                    "arguments": route.arguments,
                    "visual_evidence": visual,
                    **({"visual_requested": visual_requested} if self.general_text_only else {}),
                },
                tuple(inputs),
                parent_work_id=route.parent_work_id,
                images=pictures,
            ),
            self._on_agent_event,
        )
        result = constrain_visual_result(result, visual, request.language)
        if (result.outcome == "partial" and self.general_text_only
                and (visual_requested or inputs or pictures)):
            return result, "unsupported_input"
        return result, ""

    async def _route_execution(self, request: DelegateRequest) -> _ExecutionRoute:
        objective = request.query.strip()
        if not objective:
            raise BackendError(self.name, "delegate objective must not be empty")
        if request.tool_batch is not None and request.tool_batch.direct_general:
            from harness.protocol.direct import is_followup, is_progress

            if is_progress(objective):
                args = progress_resolution(objective, self._progress_targets(request))
                return _ExecutionRoute(objective, "progress_query", args)
            parent = None
            if is_followup(objective):
                # A failed latest task cannot silently select an older thread.
                last = next((w for w in self._progress_targets(request)
                             if w["capability"] == "general"), None)
                if last and any(w["work_id"] == last["work_id"] for w in self._general_history(request)):
                    parent = last["work_id"]
            return _ExecutionRoute(
                objective, "general", {"input_mode": request.input_mode.value}, parent
            )
        planner = self._require_planner()
        capabilities = routing_contracts(self._skills.routing_contracts)
        history = self._general_history(request)
        decision = await planner.route_capability(
            objective,
            capabilities,
            evidence=_evidence_summary(request),
            session_context={
                **_session_summary(request),
                "general_history": history,
                "progress_targets": self._progress_targets(request),
            },
        )
        capability, arguments = validated_arguments(decision, capabilities, self.name)
        if capability == "progress_query":
            target_id = arguments.get("target_work_id")
            if arguments["resolution"] == "matched":
                if target_id not in {
                    item["work_id"] for item in self._progress_targets(request)
                }:
                    raise BackendError(self.name, "invalid progress query target")
            elif target_id is not None:
                raise BackendError(
                    self.name, "unresolved query must not specify a target"
                )
        parent_id = decision.get("continuation_of")
        if parent_id is not None and (
            capability != "general"
            or not isinstance(parent_id, str)
            or parent_id not in {item["work_id"] for item in history}
            or parent_id
            not in {item["work_id"] for item in self._general_history(request)}
        ):
            raise BackendError(self.name, "invalid or unavailable continuation target")
        return _ExecutionRoute(objective, capability, dict(arguments), parent_id)

    def _progress_targets(self, request):
        return progress_targets(request, self._works.works.values(), self._retired_history)

    def _general_history(self, request):
        return general_history(request, self._works.works.values(), self._retired_history)

    def close_session_history(self, session_id):
        self.progress_reporter.forget_session(session_id)
        self.feedback.forget_session(session_id)
        for key, (request, _) in tuple(self._feedback_routes.items()):
            if request.session_id == session_id:
                self._feedback_routes.pop(key, None)
        self._retired_history.update(
            w.work_id for w in self._works.works.values() if w.session_id == session_id
        )
        forget = getattr(self._general, "forget_session", None)
        if forget is not None:
            forget(session_id)

    async def oralize(
        self,
        request: DelegateRequest,
        source: BackendResponse,
    ) -> BackendResponse:
        work = self._works.get(request.work_id)
        if work is not None:
            async with self._state_lock:
                if work.state in {WorkState.CANCELLING, WorkState.CANCELLED}:
                    work.set_state(WorkState.CANCELLED)
                    self._works.done_event(work.work_id).set()
                    raise asyncio.CancelledError
                current = asyncio.current_task()
                if current is not None:
                    self._active_tasks[work.work_id] = current
        try:
            # All execution branches share the same final spoken rendering.
            # The selected direct provider therefore polishes multimodal,
            # General Agent and Skill output consistently.
            if source.raw_metadata.get("progress_query"):
                return source
            response = await self._direct_backend.oralize(request, source)
            if not isinstance(response, BackendResponse) or not response.text.strip():
                raise ValueError("empty final Polish")
            return response
        except asyncio.CancelledError:
            # wait_for also cancels this child when Polish times out. Only an
            # explicit Work cancellation owns the business cancellation state.
            if work is not None and work.state is WorkState.CANCELLING:
                await self._cancel_running_work(work)
            raise

    def prepare_terminal_result(self, result: DelegateResult) -> DelegateResult:
        """Long General failures also deserve a fresh delivery window."""
        work = self._works.get(result.work_id)
        if (
            work is not None
            and work.state in {WorkState.CANCELLED, WorkState.CANCELLING}
            and result.metadata.get("kind") != "cancelled"
        ):
            raise asyncio.CancelledError
        if work is None or work.capability != "general":
            return result
        metadata = deepcopy(result.metadata)
        metadata["stale"] = False
        metadata.setdefault("execution", {}).update(
            capability="general", work_id=work.work_id
        )
        return replace(
            result,
            expires_at_ms=result.completed_at_ms
            + int(self._general_config.result_ttl_s * 1000),
            metadata=metadata,
        )

    async def observe_terminal_result(self, result: DelegateResult) -> None:
        """Commit Work state from the complete Harness pipeline outcome."""

        async with self._state_lock:
            work = self._works.get(result.work_id)
            if work is None:
                return
            if work.state in {WorkState.CANCELLING, WorkState.CANCELLED}:
                work.set_state(WorkState.CANCELLED)
            elif work.fault or result.metadata.get("fallback"):
                if not work.fault:
                    self.record_fault(
                        work.work_id, ApiNotConfiguredError("capability unavailable")
                    )
                work.set_state(WorkState.FAILED)
            elif result.metadata.get("native_feedback") and work.execution_outcome == "failed":
                work.set_state(WorkState.FAILED)
            elif result.status == "completed":
                if work.state is WorkState.RUNNING:
                    work.set_state(WorkState.COMPLETED)
                # A provider exception may intentionally leave a speakable
                # fallback result while the business Work remains failed.
            elif work.state in {
                WorkState.QUEUED,
                WorkState.RUNNING,
                WorkState.COMPLETED,
            }:
                work.error = result.error or "delegate pipeline failed"
                work.set_state(WorkState.FAILED)
            work.phase = str(work.state)
            self.feedback.changed(work)
            self._active_tasks.pop(work.work_id, None)
            self._works.done_event(work.work_id).set()
            self._works.refresh_queue_positions()

    async def aclose(self) -> None:
        await self.progress_reporter.close()
        tasks = tuple(
            {t for t in self._active_tasks.values() if t is not asyncio.current_task()}
        )
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self._general.aclose()
        self.journal.close()
        close = getattr(self._direct_backend, "aclose", None)
        if callable(close):
            await close()

    def get_work(self, work_id: str) -> dict[str, Any] | None:
        """Return a detached public snapshot, never the mutable Work object."""

        work = self._works.get(work_id)
        return work.snapshot() if work is not None else None

    def list(
        self,
        *,
        active_only: bool = False,
        newest_first: bool = True,
    ) -> list[dict[str, object]]:
        return self._works.snapshots(
            active_only=active_only,
            newest_first=newest_first,
        )

    def list_works(self, *, active_only: bool = False) -> list[dict[str, object]]:
        return self.list(active_only=active_only)

    async def mark_delivering(self, work_id: str) -> dict[str, Any]:
        async with self._state_lock:
            work = self._require_work(work_id)
            if work.state is WorkState.DELIVERING:
                return work.snapshot()
            self._require_state(work, WorkState.COMPLETED, "deliver")
            work.delivery_attempts += 1
            work.set_state(WorkState.DELIVERING)
            work.delivery_status = "delivering"
            self.feedback.changed(work)
            return work.snapshot()

    async def mark_delivered(self, work_id: str) -> dict[str, Any]:
        async with self._state_lock:
            work = self._require_work(work_id)
            if work.state is WorkState.DELIVERED:
                return work.snapshot()
            self._require_state(work, WorkState.DELIVERING, "mark delivered")
            work.set_state(WorkState.DELIVERED)
            work.delivery_status = "delivered"
            self.feedback.changed(work)
            return work.snapshot()

    async def mark_delivery_failed(self, work_id: str, error: str) -> dict[str, Any]:
        """Stop retrying a completed/delivering work after delivery failures."""

        async with self._state_lock:
            work = self._require_work(work_id)
            if work.state is WorkState.FAILED:
                return work.snapshot()
            if work.state not in {WorkState.COMPLETED, WorkState.DELIVERING}:
                raise ValueError(
                    f"cannot fail delivery for work {work.work_id} in state {work.state}"
                )
            work.delivery_error = local_text(
                "结果未能确认送达，请查看已保存的任务结果。", work.language
            )
            work.delivery_status = "failed"
            work.set_state(WorkState.COMPLETED)
            self.feedback.changed(work)
            return work.snapshot()

    async def cancel(self, work_id: str) -> dict[str, Any]:
        """Cancel cancellable work and wait until an executing call acknowledges it."""

        async with self._state_lock:
            work = self._require_work(work_id)
            if work.state not in self._CANCELLABLE_STATES:
                raise ValueError(f"work cannot be cancelled in state {work.state}")
            done = self._works.done_event(work_id)
            task = self._active_tasks.get(work_id)
            if work.state is WorkState.RUNNING:
                work.set_state(WorkState.CANCELLING)
                wait_for_task = (
                    task is not None
                    and not task.done()
                    and task is not asyncio.current_task()
                )
                if not wait_for_task:
                    work.set_state(WorkState.CANCELLED)
                    done.set()
            else:
                work.set_state(WorkState.CANCELLED)
                done.set()
                wait_for_task = False
            self._works.refresh_queue_positions()

        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if wait_for_task:
            await done.wait()
        work = self._require_work(work_id)
        if work.execution_outcome != "unknown":
            work.execution_outcome = "cancelled"
        self.feedback.changed(work)
        route = self._feedback_routes.get(work_id)
        if route and not any(r["terminal"] for r in work.feedback_records):
            _request, publish = route
            now = time.time_ns() // 1_000_000
            result = DelegateResult(
                work_id,
                work.session_id,
                "cancelled",
                spoken_text=local_text("任务已取消。", work.language),
                completed_at_ms=now,
                metadata={"kind": "cancelled"},
            )
            await publish(self.feedback.terminal(result))
        return work.snapshot()

    cancel_work = cancel

    async def accept_work(self, request: DelegateRequest) -> Work:
        work = Work(
            work_id=request.work_id,
            objective=request.query,
            session_id=request.session_id,
            language=str(request.language),
            snapshot_id=request.snapshot.snapshot_id,
            capability="unrouted",
        )
        async with self._state_lock:
            self._works.register(work)
            self.feedback.changed(work)
            self._works.refresh_queue_positions()
        return work

    def bind_work_task(self, work_id, task):
        self._active_tasks[work_id] = task

    async def _start_work(self, work):
        async with self._state_lock:
            if work.state in {WorkState.CANCELLED, WorkState.CANCELLING}:
                raise asyncio.CancelledError
            if work.state is not WorkState.QUEUED:
                raise BackendError(self.name, "duplicate delegate execution")
            work.set_state(WorkState.RUNNING)
            work.phase = "routing"
            work.execution_outcome = "running"
            self.feedback.changed(work)
            self._active_tasks[work.work_id] = asyncio.current_task()
            self._works.refresh_queue_positions()

    async def observe_cancelled(self, work_id):
        work = self._works.get(work_id)
        if work is not None and work.state in self._CANCELLABLE_STATES | {
            WorkState.CANCELLING
        }:
            await self._cancel_running_work(work)

    async def _on_agent_event(self, event):
        async with self._state_lock:
            work = self._works.get(event.work_id)
            if (
                work is None
                or work.session_id != event.session_id
                or (
                    work.state is not WorkState.RUNNING
                    and not (
                        event.kind == "cancelled" and work.state is WorkState.CANCELLING
                    )
                )
            ):
                return
            details = deepcopy(event.details)
            work.agent_events.append(
                {
                    "kind": event.kind,
                    "at_ms": time.time_ns() // 1_000_000,
                    "details": details,
                }
            )
            del work.agent_events[:-200]
            old_phase = work.phase
            if (
                event.kind == "cancelled"
                and details.get("background_terminals_cleaned") is False
            ):
                work.execution_outcome = "unknown"
                work.fault = {
                    "code": "STOP_UNCONFIRMED",
                    "message": local_text(
                        "已请求停止任务，但无法确认所有后台工具均已停止。",
                        work.language,
                    ),
                }
            work.phase = {
                "queued": "waiting_agent",
                "running": "agent",
                "started": "agent",
                "completed": "polish",
            }.get(event.kind, work.phase)
            if work.phase != old_phase:
                self.feedback.changed(work)

    def get_work_result(self, session_id, work_id):
        work = self._require_work(work_id)
        if work.session_id != session_id or work_id in self._retired_history:
            raise ValueError("work belongs to another session")
        return deepcopy(work.result)

    def read_work_artifact(self, session_id, work_id, index):
        result = self.get_work_result(session_id, work_id)
        artifacts = result.get("artifacts", []) if result else []
        if type(index) is not int or not 0 <= index < len(artifacts):
            raise ValueError("unknown work artifact")
        artifact = artifacts[index]
        path = Path(artifact["path"])
        root = (Path(self._general_config.workspace)
                if isinstance(self._general, CodexAgentProvider) else path.parent)
        with private_input(root, path.relative_to(root)) as stream:
            data = stream.read(artifact["size_bytes"] + 1)
        if len(data) != artifact["size_bytes"]:
            raise ValueError("artifact size changed")
        if hashlib.sha256(data).hexdigest() != artifact["sha256"]:
            raise ValueError("artifact changed since the Agent verified it")
        return data

    def get_work_events(self, session_id, work_id):
        work = self._require_work(work_id)
        if work.session_id != session_id or work_id in self._retired_history:
            raise ValueError("work belongs to another session")
        return deepcopy(work.agent_events)

    async def _record_work_output(self, work: Work, payload: dict[str, Any]) -> None:
        cancelled = False
        async with self._state_lock:
            if work.state in {WorkState.CANCELLING, WorkState.CANCELLED}:
                work.set_state(WorkState.CANCELLED)
                cancelled = True
            else:
                work.result = deepcopy(payload)
                work.execution_outcome = payload.get("outcome", "completed")
                work.phase = "polish"
                self.feedback.changed(work)
            self._works.refresh_queue_positions()
        if cancelled:
            raise asyncio.CancelledError

    async def _fail_work(self, work: Work, exc: Exception, *, batch=None) -> None:
        async with self._state_lock:
            if work.state not in {WorkState.CANCELLED, WorkState.CANCELLING}:
                if batch is not None:
                    work.result = {
                        **(work.result or {}),
                        "tool_calls": batch.records(backend_failed=True),
                        "outcome": "failed",
                    }
                self.record_fault(work.work_id, exc)
                work.set_state(WorkState.FAILED)
                self.feedback.changed(work)
            else:
                work.set_state(WorkState.CANCELLED)
                if work.execution_outcome != "unknown":
                    work.execution_outcome = "cancelled"
            work.phase = str(work.state)
            self.feedback.changed(work)
            self._active_tasks.pop(work.work_id, None)
            self._works.done_event(work.work_id).set()
            self._works.refresh_queue_positions()

    async def _cancel_running_work(self, work: Work) -> None:
        async with self._state_lock:
            work.set_state(WorkState.CANCELLED)
            if work.execution_outcome != "unknown":
                work.execution_outcome = "cancelled"
            work.phase = "cancelled"
            work.phase = str(work.state)
            self.feedback.changed(work)
            self._active_tasks.pop(work.work_id, None)
            self._works.done_event(work.work_id).set()
            self._works.refresh_queue_positions()

    def _require_planner(self) -> PlannerLike:
        if self._planner is None:
            raise ApiNotConfiguredError("planner is not configured")
        return self._planner

    def _require_work(self, work_id: str) -> Work:
        work = self._works.get(work_id)
        if work is None:
            raise ValueError(f"unknown work_id: {work_id}")
        return work

    @staticmethod
    def _require_state(work: Work, expected: WorkState, action: str) -> None:
        if work.state is not expected:
            raise ValueError(
                f"cannot {action} work {work.work_id} in state {work.state}"
            )


def _planned_response(
    payload: Any,
    *,
    provider: str,
    model: str,
    work_id: str,
    started_ns: int,
    capability: str,
) -> BackendResponse:
    if not isinstance(payload, dict):
        raise BackendError(
            AgentDelegateBackend.name, "agent execution must return an object"
        )
    speech = payload.get("speech")
    if not isinstance(speech, str) or not speech.strip():
        raise BackendError(
            AgentDelegateBackend.name, "agent execution result is missing speech"
        )
    return BackendResponse(
        text=speech.strip(),
        provider=provider,
        model=model,
        latency_ms=int((time.perf_counter_ns() - started_ns) // 1_000_000),
        work_id=work_id,
        raw_metadata={
            "capability": capability,
            "agent_result": dict(payload),
        },
    )


def _response_payload(response: BackendResponse) -> dict[str, Any]:
    return {
        "ok": True,
        "speech": response.text,
        "provider": response.provider,
        "model": response.model,
        "latency_ms": response.latency_ms,
    }


__all__ = ["AgentDelegateBackend"]


@asynccontextmanager
async def _admission(scheduler, timeout_s=300):
    if scheduler is None:
        yield
    else:
        admission = scheduler.acquire()
        await asyncio.wait_for(admission.__aenter__(), timeout_s)
        try:
            yield
        finally:
            await admission.__aexit__(None, None, None)
