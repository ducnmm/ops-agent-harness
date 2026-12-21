from __future__ import annotations

import json
import time
import uuid
from typing import Any, Literal

import httpx

from ops_harness.config import Settings
from ops_harness.llm.base import (
    FinalAnswerAction,
    LLMDriver,
    LLMResult,
    MalformedLLMResponseError,
    ToolCallAction,
)
from ops_harness.llm.mock_driver import MockLLMDriver
from ops_harness.models import MessageRecord


def _format_messages_as_text_history(messages: list[MessageRecord]) -> list[dict[str, str]]:
    """Serialize harness message records into clean role/content turns for JSON-envelope prompting."""
    out: list[dict[str, str]] = []
    for m in messages:
        if m.role == "assistant" and m.tool_name:
            payload = {
                "action": "tool_call",
                "tool_call_id": m.tool_call_id,
                "tool_name": m.tool_name,
                "arguments": m.tool_args or {},
                "thought": m.content or "",
            }
            out.append({"role": "assistant", "content": json.dumps(payload)})
        elif m.role == "tool":
            out.append(
                {
                    "role": "user",
                    "content": f"[TOOL_RESULT name={m.tool_name} call_id={m.tool_call_id}]\n{m.content or ''}",
                }
            )
        else:
            out.append({"role": m.role, "content": m.content or ""})
    return out


def build_anthropic_messages(messages: list[MessageRecord]) -> tuple[str, list[dict[str, Any]]]:
    """
    Build Anthropic-compliant `(system_prompt, messages)` payload.

    Anthropic requires strict user/assistant role alternation; consecutive messages of the same
    role (e.g. a `[FORMAT_ERROR]` user feedback turn right after the initial user turn, or a
    `tool_result` followed by a user turn) are safely merged into combined content block arrays.
    """
    system_parts = [m.content.strip() for m in messages if m.role == "system" and m.content and m.content.strip()]
    anth_msgs: list[dict[str, Any]] = []

    def _append_blocks(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if anth_msgs and anth_msgs[-1]["role"] == role:
            anth_msgs[-1]["content"].extend(blocks)
        else:
            anth_msgs.append({"role": role, "content": list(blocks)})

    for m in messages:
        if m.role == "system":
            continue
        if m.role == "assistant" and m.tool_name:
            blocks: list[dict[str, Any]] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            blocks.append(
                {
                    "type": "tool_use",
                    "id": m.tool_call_id or f"toolu_{uuid.uuid4().hex[:8]}",
                    "name": m.tool_name,
                    "input": m.tool_args or {},
                }
            )
            _append_blocks("assistant", blocks)
        elif m.role == "tool":
            _append_blocks(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": m.tool_call_id or "toolu_unknown",
                        "content": m.content or "{}",
                    }
                ],
            )
        else:
            _append_blocks(m.role, [{"type": "text", "text": m.content or ""}])

    return "\n\n".join(system_parts), anth_msgs


def build_gemini_payload(messages: list[MessageRecord], tools: list[dict[str, Any]]) -> dict[str, Any]:
    """Build Gemini generateContent payload preserving harness SYSTEM_PROMPT inside systemInstruction."""
    system_parts = [m.content.strip() for m in messages if m.role == "system" and m.content and m.content.strip()]
    format_guide = (
        "Respond ONLY with valid JSON matching either:\n"
        '{"action":"tool_call","thought":"...","tool_name":"<name>","arguments":{...}}\n'
        'or {"action":"final_answer","thought":"...","answer":"..."}\n'
        f"Available tools: {json.dumps(tools)}"
    )
    full_system = "\n\n".join([*system_parts, format_guide])

    history = _format_messages_as_text_history(messages)
    contents: list[dict[str, Any]] = []
    for item in history:
        if item["role"] == "system":
            continue
        role = "model" if item["role"] == "assistant" else "user"
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].append({"text": item["content"]})
        else:
            contents.append({"role": role, "parts": [{"text": item["content"]}]})

    return {
        "systemInstruction": {"parts": [{"text": full_system}]},
        "contents": contents,
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }


class OpenAICompatibleDriver:
    """Supports OpenAI, DeepSeek, OpenRouter, vLLM, or Ollama via native function calling."""

    response_mode: Literal["native_tools", "json_envelope"] = "native_tools"

    def __init__(
        self,
        *,
        api_key: str = "",
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_sec: float = 20.0,
    ) -> None:
        self.provider_name = "openai"
        self.model_name = model
        self.api_key = api_key
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.timeout_sec = timeout_sec

    def build_request_body(
        self,
        *,
        messages: list[MessageRecord],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        api_messages = []
        for m in messages:
            if m.role == "assistant" and m.tool_name:
                api_messages.append(
                    {
                        "role": "assistant",
                        "content": m.content or None,
                        "tool_calls": [
                            {
                                "id": m.tool_call_id or f"call_{uuid.uuid4().hex[:8]}",
                                "type": "function",
                                "function": {
                                    "name": m.tool_name,
                                    "arguments": json.dumps(m.tool_args or {}),
                                },
                            }
                        ],
                    }
                )
            elif m.role == "tool":
                api_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.tool_call_id or "call_unknown",
                        "content": m.content or "{}",
                    }
                )
            else:
                api_messages.append({"role": m.role, "content": m.content or ""})

        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in tools
        ]

        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": api_messages,
            "temperature": 0.1,
        }
        if openai_tools:
            body["tools"] = openai_tools
            body["tool_choice"] = "auto"
            body["parallel_tool_calls"] = False
        return body

    async def complete(
        self,
        *,
        messages: list[MessageRecord],
        tools: list[dict[str, Any]],
        step_idx: int,
    ) -> LLMResult:
        started = time.perf_counter()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = self.build_request_body(messages=messages, tools=tools)

        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        choice = data["choices"][0]["message"]
        usage = data.get("usage")
        tool_calls = choice.get("tool_calls") or []
        if tool_calls:
            tc = tool_calls[0]
            raw_args = tc["function"].get("arguments", "{}")
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError as exc:
                raise MalformedLLMResponseError(
                    f"Malformed tool arguments JSON from OpenAI: {exc.msg}",
                    raw_output=str(raw_args),
                ) from exc
            if not isinstance(parsed_args, dict):
                raise MalformedLLMResponseError("Tool arguments must decode to a JSON object.", raw_output=str(raw_args))
            return LLMResult(
                action=ToolCallAction(
                    tool_call_id=tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    tool_name=tc["function"]["name"],
                    arguments=parsed_args,
                    thought=str(choice.get("content") or ""),
                ),
                latency_ms=elapsed_ms,
                usage=usage,
            )

        content = str(choice.get("content") or "").strip()
        if not content:
            raise MalformedLLMResponseError("OpenAI returned empty content and no tool_calls.")
        return LLMResult(
            action=FinalAnswerAction(answer=content),
            latency_ms=elapsed_ms,
            usage=usage,
        )


class AnthropicDriver:
    """Anthropic Messages API driver using native tool_use blocks and strict role alternation."""

    response_mode: Literal["native_tools", "json_envelope"] = "native_tools"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-3-5-sonnet-latest",
        timeout_sec: float = 20.0,
    ) -> None:
        self.provider_name = "anthropic"
        self.model_name = model
        self.api_key = api_key
        self.timeout_sec = timeout_sec

    async def complete(
        self,
        *,
        messages: list[MessageRecord],
        tools: list[dict[str, Any]],
        step_idx: int,
    ) -> LLMResult:
        started = time.perf_counter()
        system_text, anth_msgs = build_anthropic_messages(messages)
        anth_tools = [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["parameters"],
            }
            for t in tools
        ]
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body = {
            "model": self.model_name,
            "max_tokens": 1024,
            "system": system_text,
            "messages": anth_msgs,
            "tools": anth_tools,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        }
        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post("https://api.anthropic.com/v1/messages", headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        thought_parts: list[str] = []
        for block in data.get("content", []):
            if block.get("type") == "text":
                thought_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_input = block.get("input")
                if not isinstance(tool_input, dict):
                    raise MalformedLLMResponseError("Anthropic tool_use input is not an object.")
                return LLMResult(
                    action=ToolCallAction(
                        tool_call_id=block.get("id") or f"toolu_{uuid.uuid4().hex[:8]}",
                        tool_name=block["name"],
                        arguments=tool_input,
                        thought=" ".join(thought_parts).strip(),
                    ),
                    latency_ms=elapsed_ms,
                    usage=data.get("usage"),
                )

        answer = "\n".join(p for p in thought_parts if p.strip()).strip()
        if not answer:
            raise MalformedLLMResponseError("Anthropic returned empty content and no tool_use block.")
        return LLMResult(action=FinalAnswerAction(answer=answer), latency_ms=elapsed_ms, usage=data.get("usage"))


class GeminiDriver:
    """Google Gemini REST driver using strict JSON action envelope with full SYSTEM_PROMPT."""

    response_mode: Literal["native_tools", "json_envelope"] = "json_envelope"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.0-flash",
        timeout_sec: float = 20.0,
    ) -> None:
        self.provider_name = "gemini"
        self.model_name = model
        self.api_key = api_key
        self.timeout_sec = timeout_sec

    def build_request(
        self,
        *,
        messages: list[MessageRecord],
        tools: list[dict[str, Any]],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Build URL (no key in query string), headers (x-goog-api-key), and JSON body."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = build_gemini_payload(messages, tools)
        return url, headers, payload

    async def complete(
        self,
        *,
        messages: list[MessageRecord],
        tools: list[dict[str, Any]],
        step_idx: int,
    ) -> LLMResult:
        started = time.perf_counter()
        url, headers, payload = self.build_request(messages=messages, tools=tools)
        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        raw_text = "".join(p.get("text", "") for p in parts)
        return LLMResult(raw_text=raw_text, latency_ms=elapsed_ms)


def create_llm_driver(settings: Settings) -> LLMDriver:
    """Instantiate configured LLM driver; never silently fall back to mock on misconfiguration."""
    if settings.llm_provider == "mock":
        return MockLLMDriver()

    if settings.llm_provider == "openai":
        has_custom_base = bool(settings.llm_base_url.strip())
        if not settings.llm_api_key.strip() and not has_custom_base:
            raise ValueError(
                "LLM_API_KEY is required when LLM_PROVIDER='openai' without a custom LLM_BASE_URL. "
                "Set LLM_PROVIDER=mock for offline mode, or set LLM_BASE_URL (e.g., http://localhost:11434/v1) for Ollama/vLLM."
            )
        return OpenAICompatibleDriver(
            api_key=settings.llm_api_key.strip(),
            model=settings.llm_model,
            base_url=settings.llm_base_url.strip() or "https://api.openai.com/v1",
            timeout_sec=settings.llm_timeout_sec,
        )

    if settings.llm_provider == "anthropic":
        if not settings.llm_api_key.strip():
            raise ValueError(
                "LLM_API_KEY is required when LLM_PROVIDER='anthropic'. Set LLM_PROVIDER=mock for offline mode."
            )
        return AnthropicDriver(
            api_key=settings.llm_api_key.strip(),
            model=settings.llm_model,
            timeout_sec=settings.llm_timeout_sec,
        )

    if settings.llm_provider == "gemini":
        if not settings.llm_api_key.strip():
            raise ValueError(
                "LLM_API_KEY is required when LLM_PROVIDER='gemini'. Set LLM_PROVIDER=mock for offline mode."
            )
        return GeminiDriver(
            api_key=settings.llm_api_key.strip(),
            model=settings.llm_model,
            timeout_sec=settings.llm_timeout_sec,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider!r}")
