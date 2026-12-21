from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Callable

from ops_harness.config import Settings
from ops_harness.llm import (
    FinalAnswerAction,
    LLMDriver,
    MalformedLLMResponseError,
    ToolCallAction,
    parse_raw_llm_output,
)
from ops_harness.models import (
    ApprovalRecord,
    ApprovalStatus,
    EventType,
    RunDetailResponse,
    RunRecord,
    RunStatus,
    RunTraceResponse,
    TraceEventRecord,
)
from ops_harness.storage import SQLiteRepository
from ops_harness.tools import (
    ToolExecutionContext,
    ToolExecutor,
    ToolRegistry,
    redact_payload,
    redact_text,
)

SYSTEM_PROMPT = (
    "You are an Operations Assistant running inside a safety-controlled Agent Harness. "
    "Use `get_service_status` to inspect live services and `search_knowledge_base` to consult internal runbooks "
    "and escalation policies. Always write `search_knowledge_base` queries using concise English keywords "
    "(e.g. 'payment-api 503 outage' or 'all runbooks' to list available docs), even when the user writes in "
    "another language. Note that `error_rate_pct` is already a percentage value (e.g. 0.08 means 0.08%, NOT 8%). "
    "When service telemetry and escalation policy warrant an incident and the user asks to create or escalate "
    "an incident, invoke the `create_incident` tool directly — do NOT ask for confirmation in plain text, because "
    "the harness automatically intercepts `create_incident` and pauses for human operator approval before any side "
    "effect occurs. Always answer concisely in the same language as the user's request, grounded in tool outputs, "
    "and cite runbook IDs (e.g., KB-001) when available."
)


class RunNotFoundError(KeyError):
    """Raised when a requested run_id does not exist."""


class ApprovalConflictError(RuntimeError):
    """Raised when trying to approve/reject a run or approval that is not pending."""


EventCallback = Callable[[TraceEventRecord], None]


class AgentHarness:
    """
    pi-inspired Event-Driven Agent Execution Harness.

    Separates:
    - Typed ToolRegistry & ToolExecutor (strict input/output validation, timeout, bounded retries)
    - Explicit Event-Driven Loop (every transition emits a persisted TraceEventRecord + live callback)
    - Persistent Pausable State Machine (survives restarts across WAITING_APPROVAL -> approve/reject -> resume)
    """

    def __init__(
        self,
        *,
        settings: Settings,
        repo: SQLiteRepository,
        registry: ToolRegistry,
        executor: ToolExecutor,
        llm: LLMDriver,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.registry = registry
        self.executor = executor
        self.llm = llm

    def _emit(
        self,
        *,
        run_id: str,
        step_idx: int,
        event_type: EventType,
        tool_name: str | None = None,
        status: str | None = None,
        attempt: int = 1,
        latency_ms: float | None = None,
        payload: dict[str, Any] | None = None,
        on_event: EventCallback | None = None,
    ) -> TraceEventRecord:
        safe_payload = redact_payload(payload or {})
        event = self.repo.append_trace(
            run_id=run_id,
            step_idx=step_idx,
            event_type=event_type,
            tool_name=tool_name,
            status=status,
            attempt=attempt,
            latency_ms=latency_ms,
            payload=safe_payload,
        )
        if on_event:
            on_event(event)
        return event

    # ------------------------------------------------------------------
    # Public Entry Points (API & CLI share these exact methods)
    # ------------------------------------------------------------------

    async def start_run(
        self,
        objective: str,
        *,
        max_steps: int | None = None,
        max_duration_sec: float | None = None,
        on_event: EventCallback | None = None,
    ) -> RunDetailResponse:
        effective_steps = max_steps or self.settings.default_max_steps
        effective_duration = max_duration_sec or self.settings.default_max_duration_sec
        safe_objective = redact_text(objective)

        run = self.repo.create_run(
            objective=safe_objective,
            provider=self.llm.provider_name,
            model=self.llm.model_name,
            max_steps=effective_steps,
            max_duration_sec=effective_duration,
        )
        self.repo.append_message(run.id, role="system", content=SYSTEM_PROMPT)
        self.repo.append_message(run.id, role="user", content=safe_objective)
        self._emit(
            run_id=run.id,
            step_idx=0,
            event_type=EventType.RUN_STARTED,
            status=RunStatus.RUNNING.value,
            payload={
                "objective": safe_objective,
                "provider": self.llm.provider_name,
                "model": self.llm.model_name,
                "max_steps": effective_steps,
                "max_duration_sec": effective_duration,
            },
            on_event=on_event,
        )
        await self._execute_loop(run.id, on_event=on_event)
        return self.get_run_detail(run.id)

    async def approve_run(
        self,
        run_id: str,
        *,
        approval_id: str | None = None,
        decided_by: str = "operator",
        note: str | None = None,
        on_event: EventCallback | None = None,
    ) -> RunDetailResponse:
        run = self._require_run(run_id)
        if run.status != RunStatus.WAITING_APPROVAL:
            raise ApprovalConflictError(f"Run '{run_id}' is in status '{run.status.value}', not WAITING_APPROVAL.")

        pending = self.repo.get_approval(approval_id) if approval_id else self.repo.get_pending_approval(run_id)
        if pending is None or pending.run_id != run_id:
            raise ApprovalConflictError(f"No pending approval found for run '{run_id}'.")

        resolved = self.repo.resolve_approval_atomic(
            approval_id=pending.id,
            decision=ApprovalStatus.APPROVED,
            decided_by=decided_by,
            note=note,
        )
        if resolved is None:
            raise ApprovalConflictError(f"Approval '{pending.id}' was already resolved (idempotency guard).")

        step_idx = run.step_count
        self._emit(
            run_id=run_id,
            step_idx=step_idx,
            event_type=EventType.APPROVAL_RESOLVED,
            tool_name=resolved.tool_name,
            status="APPROVED",
            payload={"approval_id": resolved.id, "decided_by": decided_by, "note": note},
            on_event=on_event,
        )

        # Resume state -> RUNNING and execute the frozen approved tool call
        self.repo.update_run(run_id, status=RunStatus.RUNNING)
        spec = self.registry.get(resolved.tool_name)
        if spec is None:
            self.repo.update_run(
                run_id,
                status=RunStatus.FAILED_ERROR,
                error_code="TOOL_NOT_FOUND",
                error_message=f"Approved tool '{resolved.tool_name}' is no longer registered.",
                mark_completed=True,
            )
            return self.get_run_detail(run_id)

        validated_input, val_err = self.executor.validate_input(spec, resolved.args)
        if val_err or validated_input is None:
            self.repo.update_run(
                run_id,
                status=RunStatus.FAILED_ERROR,
                error_code="APPROVED_ARGS_INVALID",
                error_message=val_err or "Invalid approved arguments",
                mark_completed=True,
            )
            return self.get_run_detail(run_id)

        outcome = await self.executor.execute(
            spec,
            validated_input,
            ToolExecutionContext(run_id=run_id, step_idx=step_idx, approval_id=resolved.id),
        )
        self._record_tool_outcome(run_id, step_idx, resolved.tool_call_id, outcome, on_event=on_event)

        # Advance step count. If we have reached max_steps right after executing the approved
        # side-effecting tool, finalize cleanly (do NOT fail with FAILED_MAX_STEPS after an
        # incident was already created in the external system!).
        next_step = step_idx + 1
        self.repo.update_run(run_id, step_count=next_step)
        if next_step >= run.max_steps:
            if outcome.ok and outcome.output:
                out = outcome.output
                summary = (
                    f"Approved action `{resolved.tool_name}` completed cleanly "
                    f"(step budget {next_step}/{run.max_steps} reached after execution): "
                    f"created incident `{out.get('incident_id')}` (`{out.get('severity')}`, "
                    f"status=`{out.get('status')}`) — {out.get('title')}."
                )
                self.repo.append_message(run_id, role="assistant", content=summary)
                self.repo.update_run(
                    run_id,
                    status=RunStatus.COMPLETED,
                    final_answer=summary,
                    mark_completed=True,
                )
                self._emit(
                    run_id=run_id,
                    step_idx=next_step,
                    event_type=EventType.RUN_COMPLETED,
                    status=RunStatus.COMPLETED.value,
                    payload={"final_answer": summary, "completed_at_step_budget": True},
                    on_event=on_event,
                )
            else:
                err_msg = outcome.error_message or f"Approved tool '{resolved.tool_name}' failed."
                self.repo.update_run(
                    run_id,
                    status=RunStatus.FAILED_ERROR,
                    error_code=outcome.error_code or "APPROVED_TOOL_FAILED",
                    error_message=err_msg,
                    mark_completed=True,
                )
                self._emit(
                    run_id=run_id,
                    step_idx=next_step,
                    event_type=EventType.RUN_FAILED,
                    status=RunStatus.FAILED_ERROR.value,
                    payload={"error": err_msg},
                    on_event=on_event,
                )
            return self.get_run_detail(run_id)

        await self._execute_loop(run_id, on_event=on_event)
        return self.get_run_detail(run_id)

    async def reject_run(
        self,
        run_id: str,
        *,
        approval_id: str | None = None,
        decided_by: str = "operator",
        note: str | None = None,
        on_event: EventCallback | None = None,
    ) -> RunDetailResponse:
        run = self._require_run(run_id)
        if run.status != RunStatus.WAITING_APPROVAL:
            raise ApprovalConflictError(f"Run '{run_id}' is in status '{run.status.value}', not WAITING_APPROVAL.")

        pending = self.repo.get_approval(approval_id) if approval_id else self.repo.get_pending_approval(run_id)
        if pending is None or pending.run_id != run_id:
            raise ApprovalConflictError(f"No pending approval found for run '{run_id}'.")

        resolved = self.repo.resolve_approval_atomic(
            approval_id=pending.id,
            decision=ApprovalStatus.REJECTED,
            decided_by=decided_by,
            note=note,
        )
        if resolved is None:
            raise ApprovalConflictError(f"Approval '{pending.id}' was already resolved.")

        reason_txt = note or "Operator rejected incident creation."
        self._emit(
            run_id=run_id,
            step_idx=run.step_count,
            event_type=EventType.APPROVAL_RESOLVED,
            tool_name=resolved.tool_name,
            status="REJECTED",
            payload={"approval_id": resolved.id, "decided_by": decided_by, "note": reason_txt},
            on_event=on_event,
        )
        self.repo.append_message(
            run_id,
            role="tool",
            tool_name=resolved.tool_name,
            tool_call_id=resolved.tool_call_id,
            content=json.dumps({"ok": False, "error_code": "APPROVAL_REJECTED", "error_message": reason_txt}),
        )
        summary = (
            f"Action `{resolved.tool_name}` was **rejected** by `{decided_by}` ({reason_txt}). "
            "No incident was created in the external system."
        )
        self.repo.append_message(run_id, role="assistant", content=summary)
        self.repo.update_run(
            run_id,
            status=RunStatus.REJECTED,
            final_answer=summary,
            mark_completed=True,
        )
        self._emit(
            run_id=run_id,
            step_idx=run.step_count,
            event_type=EventType.RUN_COMPLETED,
            status=RunStatus.REJECTED.value,
            payload={"final_answer": summary},
            on_event=on_event,
        )
        return self.get_run_detail(run_id)

    def get_run_detail(self, run_id: str) -> RunDetailResponse:
        run = self._require_run(run_id)
        return RunDetailResponse(
            run=run,
            pending_approval=self.repo.get_pending_approval(run_id),
            approvals=self.repo.list_approvals(run_id),
            messages=self.repo.get_messages(run_id),
        )

    def get_run_trace(self, run_id: str) -> RunTraceResponse:
        run = self._require_run(run_id)
        events = self.repo.get_trace_events(run_id)
        total_latency = round(sum(ev.latency_ms or 0.0 for ev in events), 2)
        return RunTraceResponse(
            run_id=run.id,
            status=run.status,
            step_count=run.step_count,
            total_events=len(events),
            total_latency_ms=total_latency,
            events=events,
        )

    # ------------------------------------------------------------------
    # Core Agent Execution Loop
    # ------------------------------------------------------------------

    async def _execute_loop(self, run_id: str, *, on_event: EventCallback | None = None) -> None:
        loop_started = time.perf_counter()
        last_signature: str | None = None
        consecutive_dups = 0
        tool_schemas = self.registry.to_prompt_schemas()

        while True:
            run = self._require_run(run_id)
            if run.status != RunStatus.RUNNING:
                return

            step_idx = run.step_count
            elapsed = time.perf_counter() - loop_started

            # Guard 1: Wall-clock timeout
            if elapsed > run.max_duration_sec:
                msg = f"Execution exceeded max_duration_sec ({run.max_duration_sec:.1f}s)."
                self._emit(
                    run_id=run_id,
                    step_idx=step_idx,
                    event_type=EventType.LIMIT_REACHED,
                    status=RunStatus.TIMED_OUT.value,
                    payload={"limit": "max_duration_sec", "elapsed_sec": round(elapsed, 3), "max_duration_sec": run.max_duration_sec},
                    on_event=on_event,
                )
                self.repo.update_run(
                    run_id,
                    status=RunStatus.TIMED_OUT,
                    error_code="TIMED_OUT",
                    error_message=msg,
                    mark_completed=True,
                )
                self._emit(run_id=run_id, step_idx=step_idx, event_type=EventType.RUN_FAILED, status=RunStatus.TIMED_OUT.value, payload={"error": msg}, on_event=on_event)
                return

            # Guard 2: Max step limit
            if step_idx >= run.max_steps:
                msg = f"Execution reached max_steps limit ({run.max_steps}) without completing."
                self._emit(
                    run_id=run_id,
                    step_idx=step_idx,
                    event_type=EventType.LIMIT_REACHED,
                    status=RunStatus.FAILED_MAX_STEPS.value,
                    payload={"limit": "max_steps", "step_count": step_idx, "max_steps": run.max_steps},
                    on_event=on_event,
                )
                self.repo.update_run(
                    run_id,
                    status=RunStatus.FAILED_MAX_STEPS,
                    error_code="MAX_STEPS_EXCEEDED",
                    error_message=msg,
                    mark_completed=True,
                )
                self._emit(run_id=run_id, step_idx=step_idx, event_type=EventType.RUN_FAILED, status=RunStatus.FAILED_MAX_STEPS.value, payload={"error": msg}, on_event=on_event)
                return

            # Call LLM Driver
            messages = self.repo.get_messages(run_id)
            self._emit(
                run_id=run_id,
                step_idx=step_idx,
                event_type=EventType.LLM_REQUEST,
                status="SENT",
                payload={"message_count": len(messages), "provider": self.llm.provider_name, "model": self.llm.model_name},
                on_event=on_event,
            )

            llm_started = time.perf_counter()
            try:
                llm_res = await self.llm.complete(messages=messages, tools=tool_schemas, step_idx=step_idx)
                action = llm_res.action if llm_res.action is not None else parse_raw_llm_output(llm_res.raw_text or "")
            except MalformedLLMResponseError as exc:
                llm_latency = (time.perf_counter() - llm_started) * 1000.0
                new_malformed = run.malformed_count + 1
                self._emit(
                    run_id=run_id,
                    step_idx=step_idx,
                    event_type=EventType.LLM_MALFORMED,
                    status="MALFORMED",
                    attempt=new_malformed,
                    latency_ms=llm_latency,
                    payload={"error": str(exc), "raw_preview": (exc.raw_output or "")[:240]},
                    on_event=on_event,
                )
                if new_malformed > self.settings.max_malformed_retries:
                    fail_msg = f"LLM produced malformed responses {new_malformed} times (max_malformed_retries={self.settings.max_malformed_retries})."
                    self.repo.update_run(
                        run_id,
                        status=RunStatus.FAILED_MALFORMED,
                        malformed_count=new_malformed,
                        step_count=step_idx + 1,
                        error_code="LLM_MALFORMED_EXHAUSTED",
                        error_message=fail_msg,
                        mark_completed=True,
                    )
                    self._emit(run_id=run_id, step_idx=step_idx, event_type=EventType.RUN_FAILED, status=RunStatus.FAILED_MALFORMED.value, payload={"error": fail_msg}, on_event=on_event)
                    return

                # Self-repair feedback turn tailored to driver response_mode (native tool calling vs JSON envelope)
                self.repo.update_run(run_id, malformed_count=new_malformed, step_count=step_idx + 1)
                if getattr(self.llm, "response_mode", "json_envelope") == "native_tools":
                    repair_instruction = (
                        f"[FORMAT_ERROR] Your last response was invalid ({exc}). "
                        "Either call one of the declared tools using native tool calling with a valid JSON object of arguments, "
                        "or respond with a concise plain-text final answer."
                    )
                else:
                    repair_instruction = (
                        f"[FORMAT_ERROR] Your last response could not be parsed ({exc}). "
                        'Return ONLY valid JSON: {"action":"tool_call","tool_name":"...","arguments":{...}} '
                        'or {"action":"final_answer","answer":"..."}.'
                    )
                self.repo.append_message(run_id, role="user", content=repair_instruction)
                continue
            except Exception as exc:
                llm_latency = (time.perf_counter() - llm_started) * 1000.0
                err_msg = f"LLM provider failure ({type(exc).__name__}): {exc}"
                self.repo.update_run(
                    run_id,
                    status=RunStatus.FAILED_ERROR,
                    error_code="LLM_PROVIDER_ERROR",
                    error_message=err_msg,
                    mark_completed=True,
                )
                self._emit(
                    run_id=run_id,
                    step_idx=step_idx,
                    event_type=EventType.RUN_FAILED,
                    status=RunStatus.FAILED_ERROR.value,
                    latency_ms=llm_latency,
                    payload={"error": err_msg},
                    on_event=on_event,
                )
                return

            llm_latency = llm_res.latency_ms or ((time.perf_counter() - llm_started) * 1000.0)

            # Branch A: Final Answer
            if isinstance(action, FinalAnswerAction):
                self._emit(
                    run_id=run_id,
                    step_idx=step_idx,
                    event_type=EventType.LLM_RESPONSE,
                    status="FINAL_ANSWER",
                    latency_ms=llm_latency,
                    payload={"thought": action.thought, "answer_preview": action.answer[:240]},
                    on_event=on_event,
                )
                self.repo.append_message(run_id, role="assistant", content=action.answer)
                self.repo.update_run(
                    run_id,
                    status=RunStatus.COMPLETED,
                    step_count=step_idx + 1,
                    final_answer=action.answer,
                    mark_completed=True,
                )
                self._emit(
                    run_id=run_id,
                    step_idx=step_idx,
                    event_type=EventType.RUN_COMPLETED,
                    status=RunStatus.COMPLETED.value,
                    payload={"final_answer": action.answer},
                    on_event=on_event,
                )
                return

            # Branch B: Tool Call
            assert isinstance(action, ToolCallAction)
            self._emit(
                run_id=run_id,
                step_idx=step_idx,
                event_type=EventType.TOOL_CALL_PROPOSED,
                tool_name=action.tool_name,
                status="PROPOSED",
                latency_ms=llm_latency,
                payload={"tool_call_id": action.tool_call_id, "thought": action.thought, "arguments": action.arguments},
                on_event=on_event,
            )

            # Guard 3: Duplicate consecutive tool+args loop detector
            sig = f"{action.tool_name}:{json.dumps(action.arguments, sort_keys=True)}"
            if sig == last_signature:
                consecutive_dups += 1
            else:
                last_signature = sig
                consecutive_dups = 1

            if consecutive_dups >= self.settings.max_duplicate_tool_calls:
                msg = f"Infinite loop guard triggered: tool '{action.tool_name}' called {consecutive_dups} times consecutively with identical arguments."
                self._emit(
                    run_id=run_id,
                    step_idx=step_idx,
                    event_type=EventType.LIMIT_REACHED,
                    tool_name=action.tool_name,
                    status=RunStatus.FAILED_LOOP_DETECTED.value,
                    payload={"limit": "duplicate_tool_call", "count": consecutive_dups, "arguments": action.arguments},
                    on_event=on_event,
                )
                self.repo.update_run(
                    run_id,
                    status=RunStatus.FAILED_LOOP_DETECTED,
                    step_count=step_idx + 1,
                    error_code="DUPLICATE_LOOP_DETECTED",
                    error_message=msg,
                    mark_completed=True,
                )
                self._emit(run_id=run_id, step_idx=step_idx, event_type=EventType.RUN_FAILED, status=RunStatus.FAILED_LOOP_DETECTED.value, payload={"error": msg}, on_event=on_event)
                return

            # Persist assistant's proposed tool call in execution history
            self.repo.append_message(
                run_id,
                role="assistant",
                content=action.thought or None,
                tool_name=action.tool_name,
                tool_call_id=action.tool_call_id,
                tool_args=action.arguments,
            )

            # Check tool existence
            spec = self.registry.get(action.tool_name)
            if spec is None:
                err_payload = {
                    "ok": False,
                    "error_code": "UNKNOWN_TOOL",
                    "error_message": f"Tool '{action.tool_name}' is not registered. Allowed tools: {[t.name for t in self.registry.list_specs()]}",
                }
                self._emit(
                    run_id=run_id,
                    step_idx=step_idx,
                    event_type=EventType.TOOL_VALIDATION_FAILED,
                    tool_name=action.tool_name,
                    status="UNKNOWN_TOOL",
                    payload=err_payload,
                    on_event=on_event,
                )
                self.repo.append_message(run_id, role="tool", tool_name=action.tool_name, tool_call_id=action.tool_call_id, content=json.dumps(err_payload))
                self.repo.update_run(run_id, step_count=step_idx + 1)
                continue

            # Strict Pydantic Input Validation
            validated_input, val_err = self.executor.validate_input(spec, action.arguments)
            if val_err or validated_input is None:
                err_payload = {
                    "ok": False,
                    "error_code": "VALIDATION_ERROR",
                    "error_message": f"Invalid arguments for '{spec.name}': {val_err}",
                }
                self._emit(
                    run_id=run_id,
                    step_idx=step_idx,
                    event_type=EventType.TOOL_VALIDATION_FAILED,
                    tool_name=spec.name,
                    status="VALIDATION_ERROR",
                    payload={"arguments": action.arguments, "error": val_err},
                    on_event=on_event,
                )
                self.repo.append_message(run_id, role="tool", tool_name=spec.name, tool_call_id=action.tool_call_id, content=json.dumps(err_payload))
                self.repo.update_run(run_id, step_count=step_idx + 1)
                continue

            # Safety Gate: Pause for human approval before side-effecting tools (create_incident)
            if spec.requires_approval:
                frozen_args = validated_input.model_dump(mode="json")
                idem_raw = f"{run_id}:{action.tool_call_id}:{spec.name}:{json.dumps(frozen_args, sort_keys=True)}"
                idem_key = hashlib.sha256(idem_raw.encode("utf-8")).hexdigest()[:32]
                approval: ApprovalRecord = self.repo.create_approval(
                    run_id=run_id,
                    tool_call_id=action.tool_call_id,
                    tool_name=spec.name,
                    args=frozen_args,
                    idempotency_key=idem_key,
                )
                self.repo.update_run(run_id, status=RunStatus.WAITING_APPROVAL)
                self._emit(
                    run_id=run_id,
                    step_idx=step_idx,
                    event_type=EventType.APPROVAL_REQUESTED,
                    tool_name=spec.name,
                    status="PENDING",
                    payload={
                        "approval_id": approval.id,
                        "idempotency_key": approval.idempotency_key,
                        "arguments": frozen_args,
                    },
                    on_event=on_event,
                )
                return

            # Execute safe tool with timeout, bounded retry, and output validation
            def _on_retry(attempt_num: int, err_msg: str, delay_sec: float) -> None:
                self._emit(
                    run_id=run_id,
                    step_idx=step_idx,
                    event_type=EventType.TOOL_RETRY,
                    tool_name=spec.name,
                    status="RETRYING",
                    attempt=attempt_num,
                    payload={"error": err_msg, "backoff_sec": round(delay_sec, 3)},
                    on_event=on_event,
                )

            outcome = await self.executor.execute(
                spec,
                validated_input,
                ToolExecutionContext(run_id=run_id, step_idx=step_idx),
                on_retry=_on_retry,
            )
            self._record_tool_outcome(run_id, step_idx, action.tool_call_id, outcome, on_event=on_event)
            self.repo.update_run(run_id, step_count=step_idx + 1)

    def _record_tool_outcome(
        self,
        run_id: str,
        step_idx: int,
        tool_call_id: str,
        outcome: Any,
        *,
        on_event: EventCallback | None = None,
    ) -> None:
        if outcome.ok:
            safe_out = redact_payload(outcome.output)
            tool_msg_payload = {"ok": True, "result": safe_out}
            self._emit(
                run_id=run_id,
                step_idx=step_idx,
                event_type=EventType.TOOL_EXECUTED,
                tool_name=outcome.tool_name,
                status="OK",
                attempt=outcome.attempts,
                latency_ms=outcome.latency_ms,
                payload={"output": safe_out},
                on_event=on_event,
            )
        else:
            safe_err_msg = redact_text(outcome.error_message or "")
            tool_msg_payload = {
                "ok": False,
                "error_code": outcome.error_code,
                "error_message": safe_err_msg,
            }
            ev_type = (
                EventType.TOOL_OUTPUT_INVALID
                if outcome.error_code == "TOOL_OUTPUT_INVALID"
                else EventType.TOOL_FAILED
            )
            self._emit(
                run_id=run_id,
                step_idx=step_idx,
                event_type=ev_type,
                tool_name=outcome.tool_name,
                status=outcome.error_code or "ERROR",
                attempt=outcome.attempts,
                latency_ms=outcome.latency_ms,
                payload={"error_code": outcome.error_code, "error_message": safe_err_msg},
                on_event=on_event,
            )

        self.repo.append_message(
            run_id,
            role="tool",
            tool_name=outcome.tool_name,
            tool_call_id=tool_call_id,
            content=json.dumps(tool_msg_payload),
        )

    def _require_run(self, run_id: str) -> RunRecord:
        run = self.repo.get_run(run_id)
        if run is None:
            raise RunNotFoundError(f"Run '{run_id}' not found")
        return run
