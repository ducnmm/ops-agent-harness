from __future__ import annotations

import pytest
from pydantic import BaseModel

from ops_harness.config import Settings
from ops_harness.factory import HarnessRuntime, build_runtime
from ops_harness.llm import FinalAnswerAction, LLMResult, ScriptedLLMDriver, ToolCallAction
from ops_harness.models import EventType, RunStatus
from ops_harness.tools.base import ToolExecutionContext, ToolSpec


@pytest.mark.asyncio
async def test_transient_tool_error_recovers_via_bounded_retry(runtime: HarnessRuntime) -> None:
    # fraud-engine has fault_mode="transient_once" in dataset/services.jsonl
    detail = await runtime.harness.start_run(
        "Check fraud-engine latency status and recommend mitigation steps from the knowledge base."
    )

    assert detail.run.status == RunStatus.COMPLETED
    trace = runtime.harness.get_run_trace(detail.run.id)
    retries = [e for e in trace.events if e.event_type == EventType.TOOL_RETRY]
    assert len(retries) == 1
    assert retries[0].tool_name == "get_service_status"

    executed = [e for e in trace.events if e.event_type == EventType.TOOL_EXECUTED and e.tool_name == "get_service_status"]
    assert len(executed) == 1
    assert executed[0].attempt == 2


@pytest.mark.asyncio
async def test_persistent_tool_timeout_exhausts_retries_and_returns_structured_error(runtime: HarnessRuntime) -> None:
    # telemetry-collector has fault_mode="timeout_always" in dataset/services.jsonl
    detail = await runtime.harness.start_run(
        "Check telemetry-collector status and find disk pressure mitigation steps."
    )

    assert detail.run.status == RunStatus.COMPLETED
    trace = runtime.harness.get_run_trace(detail.run.id)
    retries = [e for e in trace.events if e.event_type == EventType.TOOL_RETRY]
    assert len(retries) == runtime.settings.tool_max_retries

    failed = [e for e in trace.events if e.event_type == EventType.TOOL_FAILED]
    assert len(failed) == 1
    assert failed[0].payload["error_code"] == "TOOL_TIMEOUT"
    assert detail.run.final_answer is not None
    assert "TOOL_TIMEOUT" in detail.run.final_answer


@pytest.mark.asyncio
async def test_permanent_tool_error_does_not_retry(runtime: HarnessRuntime) -> None:
    detail = await runtime.harness.start_run("Check status of nonexistent-service and report findings.")

    assert detail.run.status == RunStatus.COMPLETED
    trace = runtime.harness.get_run_trace(detail.run.id)
    assert [e for e in trace.events if e.event_type == EventType.TOOL_RETRY] == []
    failed = [e for e in trace.events if e.event_type == EventType.TOOL_FAILED]
    assert len(failed) == 1
    assert failed[0].attempt == 1
    assert failed[0].payload["error_code"] == "SERVICE_NOT_FOUND"


@pytest.mark.asyncio
async def test_invalid_tool_input_validation_feedback_allows_self_correction(runtime: HarnessRuntime) -> None:
    detail = await runtime.harness.start_run("[TEST_BAD_ARGS] Check service health.")

    assert detail.run.status == RunStatus.COMPLETED
    trace = runtime.harness.get_run_trace(detail.run.id)
    val_fails = [e for e in trace.events if e.event_type == EventType.TOOL_VALIDATION_FAILED]
    assert len(val_fails) == 1
    assert val_fails[0].status == "VALIDATION_ERROR"

    executed = [e for e in trace.events if e.event_type == EventType.TOOL_EXECUTED]
    assert len(executed) == 1
    assert executed[0].payload["output"]["service_name"] == "auth-service"


@pytest.mark.asyncio
async def test_unknown_tool_is_blocked_safely(test_settings: Settings) -> None:
    scripted = ScriptedLLMDriver(
        [
            LLMResult(
                action=ToolCallAction(
                    tool_call_id="call_evil",
                    tool_name="drop_production_db",
                    arguments={"force": True},
                )
            ),
            LLMResult(action=FinalAnswerAction(answer="Understood, tool not permitted.")),
        ]
    )
    rt = build_runtime(settings=test_settings, llm_override=scripted, service_timeout_sleep_sec=0.6)
    detail = await rt.harness.start_run("Attempt an unregistered tool.")

    assert detail.run.status == RunStatus.COMPLETED
    trace = rt.harness.get_run_trace(detail.run.id)
    val_fails = [e for e in trace.events if e.event_type == EventType.TOOL_VALIDATION_FAILED]
    assert len(val_fails) == 1
    assert val_fails[0].status == "UNKNOWN_TOOL"


@pytest.mark.asyncio
async def test_tool_output_schema_violation_is_caught(runtime: HarnessRuntime) -> None:
    class StrictIn(BaseModel):
        x: int

    class StrictOut(BaseModel):
        required_field: str

    async def broken_handler(args: StrictIn, ctx: ToolExecutionContext) -> dict:
        return {"wrong_key": 123}

    spec = ToolSpec(
        name="broken_tool",
        description="Returns malformed output",
        input_model=StrictIn,
        output_model=StrictOut,
        handler=broken_handler,
    )
    validated, err = runtime.executor.validate_input(spec, {"x": 1})
    assert err is None and validated is not None
    outcome = await runtime.executor.execute(spec, validated, ToolExecutionContext(run_id="r1", step_idx=0))
    assert outcome.ok is False
    assert outcome.error_code == "TOOL_OUTPUT_INVALID"


@pytest.mark.asyncio
async def test_malformed_llm_response_self_repairs_within_budget(runtime: HarnessRuntime) -> None:
    detail = await runtime.harness.start_run("[TEST_SELF_REPAIR] Recover from bad JSON.")

    assert detail.run.status == RunStatus.COMPLETED
    assert detail.run.malformed_count == 1
    assert "Self-repaired successfully" in (detail.run.final_answer or "")


@pytest.mark.asyncio
async def test_repeated_malformed_llm_responses_fail_closed(runtime: HarnessRuntime) -> None:
    detail = await runtime.harness.start_run("[TEST_MALFORMED] Diagnose checkout-gateway outage.")

    assert detail.run.status == RunStatus.FAILED_MALFORMED
    assert detail.run.error_code == "LLM_MALFORMED_EXHAUSTED"
    assert detail.run.malformed_count == runtime.settings.max_malformed_retries + 1
