from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from ops_harness.models import (
    CreateIncidentInput,
    CreateIncidentOutput,
    GetServiceStatusInput,
    GetServiceStatusOutput,
    SearchKnowledgeBaseInput,
    SearchKnowledgeBaseOutput,
)
from ops_harness.rag import KnowledgeBaseRetriever
from ops_harness.storage import SQLiteRepository
from ops_harness.tools.base import (
    PermanentToolError,
    ToolExecutionContext,
    ToolRegistry,
    ToolSpec,
    TransientToolError,
)


class MockServiceCatalog:
    """Loads service health snapshots from `services.jsonl` and simulates realistic fault modes."""

    def __init__(self, services_path: Path, *, timeout_sleep_sec: float = 10.0) -> None:
        self.services_path = Path(services_path)
        self.timeout_sleep_sec = timeout_sleep_sec
        self._services: dict[str, dict[str, Any]] = {}
        self._call_counts: dict[str, int] = {}
        self._load()

    def _load(self) -> None:
        if not self.services_path.exists():
            raise FileNotFoundError(f"Services dataset not found: {self.services_path}")
        with self.services_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                self._services[item["service_name"].lower()] = item

    def list_service_names(self) -> list[str]:
        return sorted(self._services.keys())

    def reset_fault_counters(self) -> None:
        self._call_counts.clear()

    async def get_status(self, service_name: str, run_id: str) -> GetServiceStatusOutput:
        slug = service_name.strip().lower()
        record = self._services.get(slug)
        if not record:
            raise PermanentToolError(
                "SERVICE_NOT_FOUND",
                f"Unknown service '{service_name}'. Known services: {', '.join(self.list_service_names())}",
            )

        fault_mode = record.get("fault_mode", "none")
        key = f"{run_id}:{slug}"
        self._call_counts[key] = self._call_counts.get(key, 0) + 1
        attempt_no = self._call_counts[key]

        if fault_mode == "transient_once" and attempt_no == 1:
            raise TransientToolError(
                "UPSTREAM_503",
                f"Transient telemetry probe error (HTTP 503) while querying '{slug}' on attempt 1",
            )
        if fault_mode == "timeout_always":
            await asyncio.sleep(self.timeout_sleep_sec)

        return GetServiceStatusOutput(
            service_name=record["service_name"],
            tier=record["tier"],
            status=record["status"],
            latency_p99_ms=record["latency_p99_ms"],
            error_rate_pct=record["error_rate_pct"],
            region=record["region"],
            active_alerts=record["active_alerts"],
            last_deploy=record["last_deploy"],
        )


def build_default_tool_registry(
    *,
    retriever: KnowledgeBaseRetriever,
    service_catalog: MockServiceCatalog,
    repo: SQLiteRepository,
    service_timeout_sec: float | None = None,
) -> ToolRegistry:
    """Register the three required operations assistant tools with strict schemas & safety policies."""
    registry = ToolRegistry()

    async def _search_kb(args: SearchKnowledgeBaseInput, ctx: ToolExecutionContext) -> SearchKnowledgeBaseOutput:
        mode, hits = await retriever.search(args.query, top_k=args.top_k)
        return SearchKnowledgeBaseOutput(
            query=args.query,
            retrieval_mode=mode,
            total_hits=len(hits),
            results=hits,
        )

    async def _get_status(args: GetServiceStatusInput, ctx: ToolExecutionContext) -> GetServiceStatusOutput:
        return await service_catalog.get_status(args.service_name, ctx.run_id)

    async def _create_incident(args: CreateIncidentInput, ctx: ToolExecutionContext) -> CreateIncidentOutput:
        if not ctx.approval_id:
            raise PermanentToolError(
                "APPROVAL_REQUIRED",
                "create_incident cannot execute without an approved approval_id",
            )
        rec = repo.create_incident_idempotent(
            run_id=ctx.run_id,
            approval_id=ctx.approval_id,
            title=args.title,
            description=args.description,
            severity=args.severity,
        )
        return CreateIncidentOutput(
            incident_id=rec.id,
            title=rec.title,
            description=rec.description,
            severity=rec.severity,
            status="OPEN",
            created_at=rec.created_at,
        )

    registry.register(
        ToolSpec(
            name="search_knowledge_base",
            description="Search internal SRE documentation, troubleshooting runbooks, and escalation policies.",
            input_model=SearchKnowledgeBaseInput,
            output_model=SearchKnowledgeBaseOutput,
            handler=_search_kb,
            requires_approval=False,
            retryable=True,
        )
    )
    registry.register(
        ToolSpec(
            name="get_service_status",
            description="Retrieve live health status, p99 latency, error rate, and active alerts for a service.",
            input_model=GetServiceStatusInput,
            output_model=GetServiceStatusOutput,
            handler=_get_status,
            requires_approval=False,
            retryable=True,
            timeout_sec=service_timeout_sec,
        )
    )
    registry.register(
        ToolSpec(
            name="create_incident",
            description="Create a production incident ticket (P1-P4) in the external incident management system. Requires human approval.",
            input_model=CreateIncidentInput,
            output_model=CreateIncidentOutput,
            handler=_create_incident,
            requires_approval=True,
            retryable=False,  # Side-effecting write; guarded by approval + idempotency key
        )
    )
    return registry
