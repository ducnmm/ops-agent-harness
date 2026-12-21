from __future__ import annotations

import json
import re
import uuid
from typing import Any

from ops_harness.llm.base import FinalAnswerAction, LLMResult, ToolCallAction
from ops_harness.models import MessageRecord

_KNOWN_SERVICES = [
    "payment-api",
    "auth-service",
    "checkout-gateway",
    "redis-cache",
    "search-indexer",
    "notification-worker",
    "postgres-primary",
    "fraud-engine",
    "telemetry-collector",
    "billing-ledger",
    "nonexistent-service",
]


def _extract_service_name(objective: str) -> str | None:
    lower = objective.lower()
    for svc in _KNOWN_SERVICES:
        if svc in lower:
            return svc
    # Fallback regex for slug-like service names
    m = re.search(r"\b([a-z0-9]+-[a-z0-9-]+)\b", lower)
    return m.group(1) if m else None


def _wants_incident(objective: str) -> bool:
    lower = objective.lower()
    return any(
        kw in lower
        for kw in ("incident", "escalate", "ticket", "page", "open p1", "open p2", "open p3", "create_incident", "tạo incident")
    )


def _infer_severity(status_payload: dict[str, Any], objective: str) -> str:
    lower = objective.lower()
    for sev in ("p1", "p2", "p3", "p4"):
        if re.search(rf"\b{sev}\b", lower):
            return sev.upper()
    if status_payload.get("status") == "down" or float(status_payload.get("error_rate_pct", 0)) >= 5.0:
        return "P1"
    if status_payload.get("tier") == "tier-1" and status_payload.get("status") == "degraded":
        return "P2"
    return "P3"


class MockLLMDriver:
    """
    Deterministic, zero-API-key LLM driver for realistic local demos and offline test suites.

    Handles natural ops objectives against the mock service catalog & BM25 knowledge base,
    plus explicit fault-test markers (`[TEST_MALFORMED]`, `[TEST_SELF_REPAIR]`, `[TEST_LOOP]`,
    `[TEST_DUPLICATE_LOOP]`, `[TEST_BAD_ARGS]`).
    """

    provider_name = "mock"
    model_name = "ops-mock-v1"
    response_mode = "json_envelope"

    async def complete(
        self,
        *,
        messages: list[MessageRecord],
        tools: list[dict[str, Any]],
        step_idx: int,
    ) -> LLMResult:
        user_msg = next((m.content or "" for m in messages if m.role == "user"), "")
        tool_results = [m for m in messages if m.role == "tool"]

        # --- Explicit synthetic test markers ---
        if "[TEST_MALFORMED]" in user_msg:
            return LLMResult(raw_text="{invalid-json: not closed", latency_ms=2.0)

        if "[TEST_SELF_REPAIR]" in user_msg:
            repair_prompts = [m for m in messages if m.role == "user" and "FORMAT_ERROR" in (m.content or "")]
            if not repair_prompts:
                return LLMResult(raw_text="Oops, I forgot JSON format!", latency_ms=2.0)
            return LLMResult(
                raw_text=json.dumps(
                    {
                        "action": "final_answer",
                        "thought": "Recovered valid JSON after harness self-repair feedback.",
                        "answer": "Self-repaired successfully: checked context and ready to proceed.",
                    }
                ),
                latency_ms=2.0,
            )

        if "[TEST_DUPLICATE_LOOP]" in user_msg:
            return LLMResult(
                action=ToolCallAction(
                    tool_call_id=f"call_dup_{step_idx}",
                    tool_name="get_service_status",
                    arguments={"service_name": "payment-api"},
                    thought="Repeatedly querying the exact same service with identical arguments.",
                ),
                latency_ms=2.0,
            )

        if "[TEST_LOOP]" in user_msg:
            return LLMResult(
                action=ToolCallAction(
                    tool_call_id=f"call_loop_{step_idx}",
                    tool_name="search_knowledge_base",
                    arguments={"query": f"payment-api loop check iteration {step_idx}", "top_k": 1},
                    thought=f"Endless research iteration {step_idx}.",
                ),
                latency_ms=2.0,
            )

        if "[TEST_BAD_ARGS]" in user_msg:
            validation_errors = [m for m in tool_results if "VALIDATION_ERROR" in (m.content or "")]
            if not validation_errors:
                return LLMResult(
                    action=ToolCallAction(
                        tool_call_id="call_bad_args_1",
                        tool_name="get_service_status",
                        arguments={"service_name": "!!!bad service!!!"},
                        thought="Attempting call with invalid service_name characters.",
                    ),
                    latency_ms=2.0,
                )
            if len(tool_results) == 1:
                return LLMResult(
                    action=ToolCallAction(
                        tool_call_id="call_bad_args_2",
                        tool_name="get_service_status",
                        arguments={"service_name": "auth-service"},
                        thought="Corrected service_name after validation error feedback.",
                    ),
                    latency_ms=2.0,
                )

        # --- Standard Operations Assistant Reasoning Flow ---
        service = _extract_service_name(user_msg)
        status_res = next((m for m in reversed(tool_results) if m.tool_name == "get_service_status"), None)
        kb_res = next((m for m in reversed(tool_results) if m.tool_name == "search_knowledge_base"), None)
        inc_res = next((m for m in reversed(tool_results) if m.tool_name == "create_incident"), None)

        if "[TEST_BAD_ARGS]" in user_msg and status_res is not None:
            parsed = json.loads(status_res.content or "{}")
            if parsed.get("ok"):
                return LLMResult(
                    action=FinalAnswerAction(
                        answer=f"Self-corrected arguments and verified {parsed['result']['service_name']} is {parsed['result']['status'].upper()}.",
                        thought="Tool validation feedback resolved cleanly.",
                    ),
                    latency_ms=2.0,
                )

        # Step 1: Check live service status if a service is mentioned
        if service and status_res is None:
            return LLMResult(
                action=ToolCallAction(
                    tool_call_id=f"call_{uuid.uuid4().hex[:8]}",
                    tool_name="get_service_status",
                    arguments={"service_name": service},
                    thought=f"Inspecting live health metrics and alerts for '{service}'.",
                ),
                latency_ms=4.0,
            )

        parsed_status = json.loads(status_res.content) if (status_res and status_res.content) else None
        status_ok = bool(parsed_status and parsed_status.get("ok"))
        status_data = (parsed_status or {}).get("result") or {}

        # Step 2: Search internal knowledge base (runbooks/policies) if degraded/down/error or KB query requested
        needs_kb = (
            kb_res is None
            and (
                service is None
                or not status_ok
                or status_data.get("status") in {"degraded", "down"}
                or any(k in user_msg.lower() for k in ("runbook", "policy", "knowledge", "doc", "mitigation", "escalation"))
            )
        )
        # Skip KB if permanent SERVICE_NOT_FOUND and user didn't ask about docs
        if (
            parsed_status
            and parsed_status.get("error_code") == "SERVICE_NOT_FOUND"
            and "runbook" not in user_msg.lower()
            and "doc" not in user_msg.lower()
        ):
            needs_kb = False

        if needs_kb:
            alerts_hint = " ".join(status_data.get("active_alerts") or [])
            query = f"{service or ''} {alerts_hint} {user_msg}".strip()[:220]
            return LLMResult(
                action=ToolCallAction(
                    tool_call_id=f"call_{uuid.uuid4().hex[:8]}",
                    tool_name="search_knowledge_base",
                    arguments={"query": query, "top_k": 3},
                    thought="Consulting internal SRE runbooks and escalation policies via local RAG.",
                ),
                latency_ms=4.0,
            )

        parsed_kb = json.loads(kb_res.content) if (kb_res and kb_res.content) else None
        kb_hits = ((parsed_kb or {}).get("result") or {}).get("results") or []

        # Step 3: Propose create_incident if warranted & requested, and not yet attempted
        if inc_res is None and status_ok and status_data.get("status") in {"down", "degraded"} and _wants_incident(user_msg):
            severity = _infer_severity(status_data, user_msg)
            alerts_str = "; ".join(status_data.get("active_alerts") or ["No alert details"])
            unique_refs = list(dict.fromkeys(f"{h['doc_id']} ({h['title']})" for h in kb_hits))
            kb_refs = ", ".join(unique_refs[:3]) or "Internal policy"
            return LLMResult(
                action=ToolCallAction(
                    tool_call_id=f"call_{uuid.uuid4().hex[:8]}",
                    tool_name="create_incident",
                    arguments={
                        "title": f"[{severity}] {status_data['service_name']} {status_data['status']} ({status_data['error_rate_pct']}% errors)",
                        "description": (
                            f"Service '{status_data['service_name']}' ({status_data['tier']}, {status_data['region']}) "
                            f"is currently {status_data['status']} with p99 latency {status_data['latency_p99_ms']}ms "
                            f"and error rate {status_data['error_rate_pct']}%. Active alerts: {alerts_str}. "
                            f"Last deploy: {status_data['last_deploy']}. Consulted runbooks: {kb_refs}."
                        ),
                        "severity": severity,
                    },
                    thought=f"Service meets {severity} escalation criteria; requesting human approval before opening incident.",
                ),
                latency_ms=5.0,
            )

        # Step 4: Produce grounded final answer
        sections: list[str] = []
        if parsed_status:
            if status_ok:
                alerts_txt = ", ".join(status_data.get("active_alerts") or []) or "None"
                sections.append(
                    f"**Service Status (`{status_data['service_name']}`):** `{status_data['status'].upper()}` "
                    f"(tier={status_data['tier']}, p99={status_data['latency_p99_ms']}ms, "
                    f"error_rate={status_data['error_rate_pct']}%, last_deploy={status_data['last_deploy']}; "
                    f"alerts: {alerts_txt})."
                )
            else:
                sections.append(
                    f"**Service Status Check Failed:** `{parsed_status.get('error_code')}` — "
                    f"{parsed_status.get('error_message')}"
                )

        if kb_hits:
            top = kb_hits[0]
            refs = ", ".join(f"{h['doc_id']} [{h['section']}]" for h in kb_hits[:3])
            sections.append(
                f"**Relevant Runbooks ({refs}):** Top match `{top['doc_id']} — {top['title']}` "
                f"(score={top['score']}): {top['snippet'].splitlines()[0]}"
            )

        if inc_res and inc_res.content:
            parsed_inc = json.loads(inc_res.content)
            if parsed_inc.get("ok"):
                inc_out = parsed_inc["result"]
                sections.append(
                    f"**Incident Created (Human-Approved):** `{inc_out['incident_id']}` "
                    f"(`{inc_out['severity']}`, status=`{inc_out['status']}`) — {inc_out['title']}."
                )
            else:
                sections.append(f"**Incident Action:** {parsed_inc.get('error_message')}")
        elif status_ok and status_data.get("status") == "healthy":
            sections.append("**Recommendation:** Service is healthy within normal SLOs. No incident required.")
        elif not sections:
            sections.append("No matching service or documentation found for the request. Please specify a service name or error code.")

        return LLMResult(
            action=FinalAnswerAction(
                answer="\n\n".join(sections),
                thought="Synthesized grounded ops summary from verified tool outputs.",
            ),
            latency_ms=3.0,
        )


class ScriptedLLMDriver:
    """Test helper driver that returns a predetermined sequence of LLMResults."""

    provider_name = "scripted"
    model_name = "scripted-test"
    response_mode = "json_envelope"

    def __init__(self, responses: list[LLMResult]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def complete(
        self,
        *,
        messages: list[MessageRecord],
        tools: list[dict[str, Any]],
        step_idx: int,
    ) -> LLMResult:
        self.calls += 1
        if not self._responses:
            return LLMResult(action=FinalAnswerAction(answer="Done (script exhausted)."), latency_ms=1.0)
        return self._responses.pop(0)
