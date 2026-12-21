from __future__ import annotations

import pytest

from ops_harness.config import Settings
from ops_harness.core import ApprovalConflictError
from ops_harness.factory import HarnessRuntime, build_runtime
from ops_harness.models import ApprovalStatus, EventType, RunStatus, Severity
from ops_harness.tools.base import ToolExecutionContext


@pytest.mark.asyncio
async def test_create_incident_pauses_and_resumes_across_restart(test_settings: Settings) -> None:
    rt1 = build_runtime(settings=test_settings)
    paused = await rt1.harness.start_run(
        "Investigate payment-api 503 outage, check the internal runbook, and create a P1 incident if warranted."
    )

    assert paused.run.status == RunStatus.WAITING_APPROVAL
    assert paused.pending_approval is not None
    assert paused.pending_approval.tool_name == "create_incident"
    assert paused.pending_approval.status == ApprovalStatus.PENDING
    assert paused.pending_approval.args["severity"] == "P1"
    # Side effect MUST NOT have executed prior to approval
    assert rt1.repo.list_incidents() == []

    # Simulate process restart: instantiate brand-new runtime against the same SQLite DB
    rt2 = build_runtime(settings=test_settings)
    completed = await rt2.harness.approve_run(
        paused.run.id,
        approval_id=paused.pending_approval.id,
        decided_by="oncall-sre",
        note="Confirmed P1 revenue impact",
    )

    assert completed.run.status == RunStatus.COMPLETED
    assert completed.pending_approval is None
    assert completed.run.final_answer is not None
    assert "INC-0001" in completed.run.final_answer

    incidents = rt2.repo.list_incidents()
    assert len(incidents) == 1
    assert incidents[0].id == "INC-0001"
    assert incidents[0].severity == Severity.P1

    # Idempotency: approving again must raise ApprovalConflictError and NOT create duplicate incident
    with pytest.raises(ApprovalConflictError):
        await rt2.harness.approve_run(
            paused.run.id,
            approval_id=paused.pending_approval.id,
            decided_by="oncall-sre",
        )
    assert len(rt2.repo.list_incidents()) == 1


@pytest.mark.asyncio
async def test_reject_create_incident_prevents_side_effect(runtime: HarnessRuntime) -> None:
    paused = await runtime.harness.start_run(
        "Check redis-cache memory issues using runbooks and open an appropriate incident."
    )
    assert paused.run.status == RunStatus.WAITING_APPROVAL
    assert paused.pending_approval is not None
    assert runtime.repo.list_incidents() == []

    rejected = await runtime.harness.reject_run(
        paused.run.id,
        approval_id=paused.pending_approval.id,
        decided_by="lead-sre",
        note="Already mitigated manually",
    )

    assert rejected.run.status == RunStatus.REJECTED
    assert rejected.pending_approval is None
    assert runtime.repo.list_incidents() == []
    assert rejected.approvals[0].status == ApprovalStatus.REJECTED

    trace = runtime.harness.get_run_trace(paused.run.id)
    resolved_ev = [e for e in trace.events if e.event_type == EventType.APPROVAL_RESOLVED]
    assert len(resolved_ev) == 1
    assert resolved_ev[0].status == "REJECTED"


@pytest.mark.asyncio
async def test_create_incident_tool_defense_in_depth_blocks_unapproved_direct_call(runtime: HarnessRuntime) -> None:
    spec = runtime.registry.get("create_incident")
    assert spec is not None
    validated, err = runtime.executor.validate_input(
        spec,
        {
            "title": "Unapproved direct call test",
            "description": "Attempting to bypass approval gate directly.",
            "severity": "P1",
        },
    )
    assert err is None and validated is not None
    outcome = await runtime.executor.execute(
        spec,
        validated,
        ToolExecutionContext(run_id="run_fake", step_idx=0, approval_id=None),
    )
    assert outcome.ok is False
    assert outcome.error_code == "APPROVAL_REQUIRED"
