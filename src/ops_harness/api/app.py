from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query, Response, status

from ops_harness import __version__
from ops_harness.config import Settings
from ops_harness.core import ApprovalConflictError, RunNotFoundError
from ops_harness.factory import HarnessRuntime, build_runtime
from ops_harness.models import (
    ApprovalDecisionRequest,
    CreateRunRequest,
    IncidentRecord,
    RunDetailResponse,
    RunRecord,
    RunStatus,
    RunTraceResponse,
)


def create_app(
    settings: Settings | None = None,
    runtime: HarnessRuntime | None = None,
) -> FastAPI:
    rt = runtime or build_runtime(settings=settings)

    api = FastAPI(
        title="Ops Agent Harness API",
        version=__version__,
        description=(
            "Safety-controlled Agent Harness for an Operations Assistant featuring "
            "an event-driven LLM-tool loop, local BM25/hybrid RAG, bounded retries/timeouts, "
            "human-in-the-loop incident approval, and SQLite execution tracing."
        ),
    )
    api.state.runtime = rt

    @api.get("/health", tags=["System"])
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "provider": rt.llm.provider_name,
            "model": rt.llm.model_name,
            "kb_chunks_indexed": len(rt.retriever.chunks),
            "services_loaded": len(rt.service_catalog.list_service_names()),
            "tools": [t.name for t in rt.registry.list_specs()],
        }

    @api.get("/tools", tags=["System"])
    async def list_tools() -> list[dict[str, Any]]:
        return rt.registry.to_prompt_schemas()

    @api.get("/services", tags=["System"])
    async def list_services() -> dict[str, Any]:
        return {"services": rt.service_catalog.list_service_names()}

    @api.post(
        "/runs",
        response_model=RunDetailResponse,
        tags=["Agent Runs"],
        summary="Start an agent run for an operations objective",
    )
    async def create_run(payload: CreateRunRequest, response: Response) -> RunDetailResponse:
        detail = await rt.harness.start_run(
            payload.objective,
            max_steps=payload.max_steps,
            max_duration_sec=payload.max_duration_sec,
        )
        if detail.run.status == RunStatus.WAITING_APPROVAL:
            response.status_code = status.HTTP_202_ACCEPTED
        else:
            response.status_code = status.HTTP_201_CREATED
        return detail

    @api.get("/runs", response_model=list[RunRecord], tags=["Agent Runs"])
    async def list_runs(limit: int = Query(default=20, ge=1, le=100)) -> list[RunRecord]:
        return rt.repo.list_runs(limit=limit)

    @api.get("/runs/{run_id}", response_model=RunDetailResponse, tags=["Agent Runs"])
    async def get_run(run_id: str) -> RunDetailResponse:
        try:
            return rt.harness.get_run_detail(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @api.post(
        "/runs/{run_id}/approve",
        response_model=RunDetailResponse,
        tags=["Approvals"],
        summary="Approve a pending create_incident call and resume agent execution",
    )
    async def approve_run(run_id: str, payload: ApprovalDecisionRequest | None = None) -> RunDetailResponse:
        body = payload or ApprovalDecisionRequest()
        try:
            return await rt.harness.approve_run(
                run_id,
                approval_id=body.approval_id,
                decided_by=body.decided_by,
                note=body.note,
            )
        except RunNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ApprovalConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @api.post(
        "/runs/{run_id}/reject",
        response_model=RunDetailResponse,
        tags=["Approvals"],
        summary="Reject a pending create_incident call without executing side effects",
    )
    async def reject_run(run_id: str, payload: ApprovalDecisionRequest | None = None) -> RunDetailResponse:
        body = payload or ApprovalDecisionRequest()
        try:
            return await rt.harness.reject_run(
                run_id,
                approval_id=body.approval_id,
                decided_by=body.decided_by,
                note=body.note,
            )
        except RunNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ApprovalConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @api.get("/runs/{run_id}/trace", response_model=RunTraceResponse, tags=["Observability"])
    async def get_run_trace(run_id: str) -> RunTraceResponse:
        try:
            return rt.harness.get_run_trace(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @api.get("/incidents", response_model=list[IncidentRecord], tags=["Incidents"])
    async def list_incidents(limit: int = Query(default=50, ge=1, le=200)) -> list[IncidentRecord]:
        return rt.repo.list_incidents(limit=limit)

    return api

