from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from rich.console import Console

from ops_harness.api import create_app
from ops_harness.cli.main import (
    execute_interactive_run,
    render_banner,
    render_trace_tree,
)
from ops_harness.factory import HarnessRuntime
from ops_harness.models import RunStatus


def test_fastapi_full_approval_and_trace_lifecycle(runtime: HarnessRuntime) -> None:
    api = create_app(runtime=runtime)
    client = TestClient(api)

    # Health & tools
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert "create_incident" in h.json()["tools"]

    tools = client.get("/tools")
    assert tools.status_code == 200
    assert len(tools.json()) == 3

    # Start read-only run -> 201 COMPLETED
    r_ro = client.post("/runs", json={"objective": "Check auth-service status."})
    assert r_ro.status_code == 201
    assert r_ro.json()["run"]["status"] == "COMPLETED"

    # Start P1 outage run -> 202 WAITING_APPROVAL
    r_inc = client.post(
        "/runs",
        json={"objective": "Investigate payment-api 503 outage, check runbook, and open P1 incident."},
    )
    assert r_inc.status_code == 202
    body = r_inc.json()
    run_id = body["run"]["id"]
    apr_id = body["pending_approval"]["id"]
    assert body["run"]["status"] == "WAITING_APPROVAL"
    assert client.get("/incidents").json() == []

    # Approve -> 200 COMPLETED & 1 incident created
    r_apr = client.post(
        f"/runs/{run_id}/approve",
        json={"approval_id": apr_id, "decided_by": "postman-tester", "note": "Approved"},
    )
    assert r_apr.status_code == 200
    assert r_apr.json()["run"]["status"] == "COMPLETED"
    assert len(client.get("/incidents").json()) == 1

    # Double approve -> 409 Conflict
    r_dup = client.post(f"/runs/{run_id}/approve", json={"approval_id": apr_id})
    assert r_dup.status_code == 409

    # Trace endpoint returns structured events
    r_trace = client.get(f"/runs/{run_id}/trace")
    assert r_trace.status_code == 200
    assert r_trace.json()["total_events"] >= 6

    # Nonexistent run -> 404
    assert client.get("/runs/run_does_not_exist").status_code == 404


def test_fastapi_reject_flow(runtime: HarnessRuntime) -> None:
    api = create_app(runtime=runtime)
    client = TestClient(api)

    r_inc = client.post(
        "/runs",
        json={"objective": "Check redis-cache memory issues and escalate as incident."},
    )
    assert r_inc.status_code == 202
    run_id = r_inc.json()["run"]["id"]

    r_rej = client.post(f"/runs/{run_id}/reject", json={"decided_by": "ops-lead", "note": "False alarm"})
    assert r_rej.status_code == 200
    assert r_rej.json()["run"]["status"] == "REJECTED"
    assert client.get("/incidents").json() == []


@pytest.mark.asyncio
async def test_cli_rich_rendering_approve_and_reject(runtime: HarnessRuntime) -> None:
    buf_console = Console(record=True, width=100, force_terminal=False)
    render_banner(runtime, out=buf_console)

    approved = await execute_interactive_run(
        runtime,
        "Investigate payment-api 503 outage, check runbook, and open P1 incident.",
        auto_decision="approve",
        out=buf_console,
    )
    assert approved.run.status == RunStatus.COMPLETED
    render_trace_tree(runtime, approved.run.id, out=buf_console)

    rejected = await execute_interactive_run(
        runtime,
        "Check redis-cache memory issues and escalate as incident.",
        auto_decision="reject",
        out=buf_console,
    )
    assert rejected.run.status == RunStatus.REJECTED

    rendered = buf_console.export_text()
    assert "ops-harness" in rendered
    assert "HUMAN APPROVAL REQUIRED" in rendered
    assert "INC-0001" in rendered
    assert "Execution Trace" in rendered
