from __future__ import annotations

import json

import pytest

from ops_harness.factory import HarnessRuntime
from ops_harness.models import EventType, RunStatus
from ops_harness.tools.executor import redact_payload


@pytest.mark.asyncio
async def test_healthy_service_diagnosis_completes_without_incident(runtime: HarnessRuntime) -> None:
    detail = await runtime.harness.start_run(
        "Check auth-service status and summarize whether any action is needed."
    )

    assert detail.run.status == RunStatus.COMPLETED
    assert detail.pending_approval is None
    assert detail.run.final_answer is not None
    assert "HEALTHY" in detail.run.final_answer
    assert runtime.repo.list_incidents() == []

    # Verify full execution history persisted
    roles = [m.role for m in detail.messages]
    assert roles[0] == "system"
    assert roles[1] == "user"
    assert "tool" in roles
    assert roles[-1] == "assistant"

    # Verify trace events persisted both in SQLite and JSONL log file
    trace = runtime.harness.get_run_trace(detail.run.id)
    ev_types = [e.event_type for e in trace.events]
    assert EventType.RUN_STARTED in ev_types
    assert EventType.TOOL_EXECUTED in ev_types
    assert EventType.RUN_COMPLETED in ev_types

    log_lines = runtime.settings.trace_log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == trace.total_events
    first_log = json.loads(log_lines[0])
    assert first_log["run_id"] == detail.run.id


@pytest.mark.asyncio
async def test_degraded_service_consults_local_bm25_rag_and_cites_runbook(runtime: HarnessRuntime) -> None:
    detail = await runtime.harness.start_run(
        "Investigate search-indexer lag and recommend mitigation steps from runbooks."
    )

    assert detail.run.status == RunStatus.COMPLETED
    assert detail.run.final_answer is not None
    assert "KB-005" in detail.run.final_answer

    trace = runtime.harness.get_run_trace(detail.run.id)
    executed_tools = [e.tool_name for e in trace.events if e.event_type == EventType.TOOL_EXECUTED]
    assert executed_tools == ["get_service_status", "search_knowledge_base"]


def test_secret_redaction_scrubs_api_keys_and_tokens() -> None:
    raw = {
        "api_key": "super-secret-value-1234",
        "headers": {"Authorization": "Bearer eyJhbGciOiJIUzI1NiJ9.abcdef123456"},
        "note": "leaked sk-proj-abcdefghijklmnop token in text",
    }
    redacted = redact_payload(raw)
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["headers"]["Authorization"] == "[REDACTED]"
    assert "sk-proj-" not in redacted["note"]
    assert "[REDACTED]" in redacted["note"]
