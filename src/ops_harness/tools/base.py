from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Type

from pydantic import BaseModel


class ToolError(Exception):
    """Base error raised by tool implementations."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class TransientToolError(ToolError):
    """Retryable failure (e.g., transient network error, 503, rate limit)."""


class PermanentToolError(ToolError):
    """Non-retryable domain error (e.g., unknown service, invalid permission)."""


@dataclass(frozen=True)
class ToolExecutionContext:
    run_id: str
    step_idx: int
    approval_id: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: Type[BaseModel]
    output_model: Type[BaseModel]
    handler: Callable[[BaseModel, ToolExecutionContext], Awaitable[Any]]
    requires_approval: bool = False
    retryable: bool = True
    timeout_sec: float | None = None

    def to_schema_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "requires_approval": self.requires_approval,
            "parameters": self.input_model.model_json_schema(),
        }


class ToolRegistry:
    """Explicit registry of typed tools exposed to the Agent Harness."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool '{spec.name}' is already registered")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def to_prompt_schemas(self) -> list[dict[str, Any]]:
        return [spec.to_schema_dict() for spec in self._tools.values()]
