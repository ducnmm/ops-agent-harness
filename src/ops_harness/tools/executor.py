from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from ops_harness.security import redact_payload, redact_text
from ops_harness.tools.base import (
    PermanentToolError,
    ToolExecutionContext,
    ToolSpec,
    TransientToolError,
)


@dataclass
class ToolExecutionOutcome:
    ok: bool
    tool_name: str
    output: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    attempts: int = 1
    latency_ms: float = 0.0
    retries: list[dict[str, Any]] = field(default_factory=list)


class ToolExecutor:
    """Validates tool inputs/outputs and executes with timeout + bounded exponential backoff retries."""

    def __init__(
        self,
        *,
        default_timeout_sec: float = 5.0,
        max_retries: int = 2,
        base_delay_sec: float = 0.15,
    ) -> None:
        self.default_timeout_sec = default_timeout_sec
        self.max_retries = max_retries
        self.base_delay_sec = base_delay_sec

    def validate_input(self, spec: ToolSpec, raw_args: dict[str, Any]) -> tuple[BaseModel | None, str | None]:
        try:
            validated = spec.input_model.model_validate(raw_args)
            return validated, None
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'args'}: {err['msg']}"
                for err in exc.errors()
            )
            return None, details

    async def execute(
        self,
        spec: ToolSpec,
        validated_input: BaseModel,
        ctx: ToolExecutionContext,
        *,
        on_retry: Callable[[int, str, float], None] | None = None,
    ) -> ToolExecutionOutcome:
        timeout = spec.timeout_sec if spec.timeout_sec is not None else self.default_timeout_sec
        max_attempts = (self.max_retries + 1) if spec.retryable else 1
        started = time.perf_counter()
        retry_log: list[dict[str, Any]] = []

        for attempt in range(1, max_attempts + 1):
            try:
                raw_result = await asyncio.wait_for(spec.handler(validated_input, ctx), timeout=timeout)
                # Strict output contract validation
                try:
                    if isinstance(raw_result, spec.output_model):
                        validated_out = raw_result
                    else:
                        validated_out = spec.output_model.model_validate(raw_result)
                except ValidationError as out_exc:
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    return ToolExecutionOutcome(
                        ok=False,
                        tool_name=spec.name,
                        error_code="TOOL_OUTPUT_INVALID",
                        error_message=f"Tool returned payload violating output schema: {out_exc.errors()[0]['msg']}",
                        attempts=attempt,
                        latency_ms=elapsed_ms,
                        retries=retry_log,
                    )

                elapsed_ms = (time.perf_counter() - started) * 1000.0
                return ToolExecutionOutcome(
                    ok=True,
                    tool_name=spec.name,
                    output=validated_out.model_dump(mode="json"),
                    attempts=attempt,
                    latency_ms=elapsed_ms,
                    retries=retry_log,
                )

            except PermanentToolError as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                return ToolExecutionOutcome(
                    ok=False,
                    tool_name=spec.name,
                    error_code=exc.code,
                    error_message=exc.message,
                    attempts=attempt,
                    latency_ms=elapsed_ms,
                    retries=retry_log,
                )

            except (asyncio.TimeoutError, TransientToolError) as exc:
                err_code = "TOOL_TIMEOUT" if isinstance(exc, asyncio.TimeoutError) else exc.code
                err_msg = (
                    f"Tool '{spec.name}' timed out after {timeout:.2f}s"
                    if isinstance(exc, asyncio.TimeoutError)
                    else exc.message
                )
                if attempt < max_attempts:
                    delay = self.base_delay_sec * (2 ** (attempt - 1)) + random.uniform(0.0, self.base_delay_sec * 0.5)
                    retry_log.append({"attempt": attempt, "error_code": err_code, "message": err_msg, "delay_sec": round(delay, 3)})
                    if on_retry:
                        on_retry(attempt, err_msg, delay)
                    await asyncio.sleep(delay)
                    continue

                elapsed_ms = (time.perf_counter() - started) * 1000.0
                return ToolExecutionOutcome(
                    ok=False,
                    tool_name=spec.name,
                    error_code=err_code,
                    error_message=err_msg,
                    attempts=attempt,
                    latency_ms=elapsed_ms,
                    retries=retry_log,
                )

            except Exception as exc:  # Defensive catch-all so harness never crashes
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                return ToolExecutionOutcome(
                    ok=False,
                    tool_name=spec.name,
                    error_code="TOOL_UNEXPECTED_ERROR",
                    error_message=f"{type(exc).__name__}: {exc}",
                    attempts=attempt,
                    latency_ms=elapsed_ms,
                    retries=retry_log,
                )

        # Unreachable safeguard
        return ToolExecutionOutcome(ok=False, tool_name=spec.name, error_code="TOOL_FAILED", error_message="Exhausted attempts")
