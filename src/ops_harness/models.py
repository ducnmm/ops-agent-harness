from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class RunStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    COMPLETED = "COMPLETED"
    REJECTED = "REJECTED"
    FAILED_MAX_STEPS = "FAILED_MAX_STEPS"
    TIMED_OUT = "TIMED_OUT"
    FAILED_LOOP_DETECTED = "FAILED_LOOP_DETECTED"
    FAILED_MALFORMED = "FAILED_MALFORMED"
    FAILED_ERROR = "FAILED_ERROR"

    @property
    def is_terminal(self) -> bool:
        return self in {
            RunStatus.COMPLETED,
            RunStatus.REJECTED,
            RunStatus.FAILED_MAX_STEPS,
            RunStatus.TIMED_OUT,
            RunStatus.FAILED_LOOP_DETECTED,
            RunStatus.FAILED_MALFORMED,
            RunStatus.FAILED_ERROR,
        }


class ApprovalStatus(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class EventType(str, Enum):
    RUN_STARTED = "run_started"
    LLM_REQUEST = "llm_request"
    LLM_RESPONSE = "llm_response"
    LLM_MALFORMED = "llm_malformed"
    TOOL_CALL_PROPOSED = "tool_call_proposed"
    TOOL_VALIDATION_FAILED = "tool_validation_failed"
    TOOL_RETRY = "tool_retry"
    TOOL_EXECUTED = "tool_executed"
    TOOL_FAILED = "tool_failed"
    TOOL_OUTPUT_INVALID = "tool_output_invalid"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_RESOLVED = "approval_resolved"
    LIMIT_REACHED = "limit_reached"
    RUN_COMPLETED = "run_completed"
    RUN_FAILED = "run_failed"


class Severity(str, Enum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


# ------------------------------------------------------------------------------
# Tool Input & Output Contracts (strict Pydantic validation)
# ------------------------------------------------------------------------------


class SearchKnowledgeBaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, max_length=300, description="Search query for internal SRE docs/runbooks.")
    top_k: int = Field(default=3, ge=1, le=10, description="Maximum matching sections to return.")


class KnowledgeChunkHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str
    title: str
    section: str
    category: str
    service: str
    score: float
    snippet: str


class SearchKnowledgeBaseOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    retrieval_mode: Literal["bm25", "hybrid_rrf"]
    total_hits: int
    results: list[KnowledgeChunkHit]


class GetServiceStatusInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_name: str = Field(
        ...,
        min_length=2,
        max_length=80,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Canonical service slug (e.g., payment-api, auth-service).",
    )


class GetServiceStatusOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_name: str
    tier: Literal["tier-1", "tier-2"]
    status: Literal["healthy", "degraded", "down"]
    latency_p99_ms: int = Field(..., ge=0)
    error_rate_pct: float = Field(..., ge=0.0, le=100.0)
    region: str
    active_alerts: list[str]
    last_deploy: str


class CreateIncidentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=5, max_length=160, description="Short actionable incident summary.")
    description: str = Field(..., min_length=10, max_length=2000, description="Root-cause findings, metrics, and impact.")
    severity: Severity = Field(..., description="Incident severity classification: P1, P2, P3, or P4.")


class CreateIncidentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str
    title: str
    description: str
    severity: Severity
    status: Literal["OPEN"]
    created_at: str


# ------------------------------------------------------------------------------
# Persistence & API Transfer Models
# ------------------------------------------------------------------------------


class MessageRecord(BaseModel):
    seq_no: int
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_name: str | None = None
    tool_call_id: str | None = None
    tool_args: dict[str, Any] | None = None
    created_at: str


class ApprovalRecord(BaseModel):
    id: str
    run_id: str
    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    idempotency_key: str
    status: ApprovalStatus
    decided_by: str | None = None
    decision_note: str | None = None
    decided_at: str | None = None
    created_at: str


class TraceEventRecord(BaseModel):
    seq_no: int
    run_id: str
    step_idx: int
    event_type: EventType
    tool_name: str | None = None
    status: str | None = None
    attempt: int = 1
    latency_ms: float | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class IncidentRecord(BaseModel):
    id: str
    run_id: str
    approval_id: str
    title: str
    description: str
    severity: Severity
    status: str
    created_at: str


class RunRecord(BaseModel):
    id: str
    objective: str
    status: RunStatus
    provider: str
    model: str
    step_count: int
    malformed_count: int
    max_steps: int
    max_duration_sec: float
    final_answer: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: str
    updated_at: str
    completed_at: str | None = None


class RunDetailResponse(BaseModel):
    run: RunRecord
    pending_approval: ApprovalRecord | None = None
    approvals: list[ApprovalRecord] = Field(default_factory=list)
    messages: list[MessageRecord] = Field(default_factory=list)


class RunTraceResponse(BaseModel):
    run_id: str
    status: RunStatus
    step_count: int
    total_events: int
    total_latency_ms: float
    events: list[TraceEventRecord]


class CreateRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str = Field(..., min_length=3, max_length=2000)
    max_steps: int | None = Field(default=None, ge=1, le=50)
    max_duration_sec: float | None = Field(default=None, gt=0, le=300)


class ApprovalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approval_id: str | None = Field(default=None, description="Optional explicit approval ID; defaults to active pending approval.")
    decided_by: str = Field(default="operator", min_length=1, max_length=80)
    note: str | None = Field(default=None, max_length=500)
