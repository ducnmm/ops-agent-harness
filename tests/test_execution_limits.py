from __future__ import annotations

import asyncio

import pytest

from ops_harness.config import Settings
from ops_harness.factory import HarnessRuntime, build_runtime
from ops_harness.llm import LLMResult, ToolCallAction
from ops_harness.models import EventType, MessageRecord, RunStatus


@pytest.mark.asyncio
async def test_max_steps_prevents_infinite_loop(runtime: HarnessRuntime) -> None:
    detail = await runtime.harness.start_run(
        "[TEST_LOOP] Continuously inspect payment-api until healthy.",
        max_steps=3,
    )

    assert detail.run.status == RunStatus.FAILED_MAX_STEPS
    assert detail.run.step_count == 3
    assert detail.run.error_code == "MAX_STEPS_EXCEEDED"

    trace = runtime.harness.get_run_trace(detail.run.id)
    limits = [e for e in trace.events if e.event_type == EventType.LIMIT_REACHED]
    assert len(limits) == 1
    assert limits[0].payload["limit"] == "max_steps"


@pytest.mark.asyncio
async def test_duplicate_identical_tool_calls_trigger_loop_detector(runtime: HarnessRuntime) -> None:
    detail = await runtime.harness.start_run(
        "[TEST_DUPLICATE_LOOP] Keep checking payment-api with identical args.",
        max_steps=10,
    )

    assert detail.run.status == RunStatus.FAILED_LOOP_DETECTED
    assert detail.run.error_code == "DUPLICATE_LOOP_DETECTED"
    trace = runtime.harness.get_run_trace(detail.run.id)
    limits = [e for e in trace.events if e.event_type == EventType.LIMIT_REACHED]
    assert len(limits) == 1
    assert limits[0].payload["limit"] == "duplicate_tool_call"


@pytest.mark.asyncio
async def test_max_duration_sec_enforces_wall_clock_timeout(test_settings: Settings) -> None:
    class SlowLLM:
        provider_name = "slow"
        model_name = "slow-test"

        async def complete(self, *, messages: list[MessageRecord], tools: list[dict], step_idx: int) -> LLMResult:
            await asyncio.sleep(0.08)
            return LLMResult(
                action=ToolCallAction(
                    tool_call_id=f"c_{step_idx}",
                    tool_name="search_knowledge_base",
                    arguments={"query": f"slow check {step_idx}", "top_k": 1},
                )
            )

    rt = build_runtime(settings=test_settings, llm_override=SlowLLM(), service_timeout_sleep_sec=0.6)
    detail = await rt.harness.start_run(
        "Run slow loop",
        max_steps=20,
        max_duration_sec=0.12,
    )

    assert detail.run.status == RunStatus.TIMED_OUT
    assert detail.run.error_code == "TIMED_OUT"
    trace = rt.harness.get_run_trace(detail.run.id)
    limits = [e for e in trace.events if e.event_type == EventType.LIMIT_REACHED]
    assert len(limits) == 1
    assert limits[0].payload["limit"] == "max_duration_sec"
