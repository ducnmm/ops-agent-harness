from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from ops_harness.models import MessageRecord


class MalformedLLMResponseError(Exception):
    """Raised when an LLM returns unparseable or schema-violating control output."""

    def __init__(self, message: str, raw_output: str = "") -> None:
        super().__init__(message)
        self.raw_output = raw_output


@dataclass(frozen=True)
class ToolCallAction:
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    thought: str = ""


@dataclass(frozen=True)
class FinalAnswerAction:
    answer: str
    thought: str = ""


@dataclass(frozen=True)
class LLMResult:
    """Raw or structured response returned by an LLM driver."""

    action: ToolCallAction | FinalAnswerAction | None = None
    raw_text: str | None = None
    latency_ms: float = 0.0
    usage: dict[str, int] | None = None


class LLMDriver(Protocol):
    provider_name: str
    model_name: str
    response_mode: Literal["native_tools", "json_envelope"]

    async def complete(
        self,
        *,
        messages: list[MessageRecord],
        tools: list[dict[str, Any]],
        step_idx: int,
    ) -> LLMResult: ...


_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def parse_raw_llm_output(raw_text: str) -> ToolCallAction | FinalAnswerAction:
    """Strictly parse a JSON action envelope returned by an LLM."""
    if not raw_text or not raw_text.strip():
        raise MalformedLLMResponseError("LLM returned an empty response.", raw_output=raw_text or "")

    cleaned = raw_text.strip()
    fence = _FENCE_RE.match(cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise MalformedLLMResponseError(f"Invalid JSON from LLM: {exc.msg}", raw_output=raw_text) from exc

    if not isinstance(obj, dict):
        raise MalformedLLMResponseError("LLM JSON response must be an object.", raw_output=raw_text)

    action_type = obj.get("action")
    thought = str(obj.get("thought") or "")

    if action_type == "tool_call":
        tool_name = obj.get("tool_name")
        arguments = obj.get("arguments")
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise MalformedLLMResponseError("tool_call missing valid 'tool_name' string.", raw_output=raw_text)
        if not isinstance(arguments, dict):
            raise MalformedLLMResponseError("tool_call 'arguments' must be a JSON object.", raw_output=raw_text)
        call_id = str(obj.get("tool_call_id") or f"call_{uuid.uuid4().hex[:8]}")
        return ToolCallAction(
            tool_call_id=call_id,
            tool_name=tool_name.strip(),
            arguments=arguments,
            thought=thought,
        )

    if action_type == "final_answer":
        answer = obj.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise MalformedLLMResponseError("final_answer missing non-empty 'answer' string.", raw_output=raw_text)
        return FinalAnswerAction(answer=answer.strip(), thought=thought)

    raise MalformedLLMResponseError(
        f"Unsupported 'action' value '{action_type}'. Expected 'tool_call' or 'final_answer'.",
        raw_output=raw_text,
    )
