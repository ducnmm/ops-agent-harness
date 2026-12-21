from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ops_harness.api import create_app
from ops_harness.cli.main import _truncate, app as cli_app
from ops_harness.config import Settings
from ops_harness.core.harness import SYSTEM_PROMPT
from ops_harness.factory import HarnessRuntime, build_runtime
from ops_harness.llm import (
    FinalAnswerAction,
    LLMResult,
    MalformedLLMResponseError,
    OpenAICompatibleDriver,
    build_anthropic_messages,
    build_gemini_payload,
    create_llm_driver,
)
from ops_harness.models import MessageRecord, RunStatus

REPO_ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------
# Section B: Real LLM provider fixes
# ------------------------------------------------------------------


def test_create_llm_driver_allows_local_ollama_without_api_key() -> None:
    cfg = Settings(
        llm_provider="openai",
        llm_api_key="",
        llm_base_url="http://localhost:11434/v1",
        llm_model="qwen2.5:14b",
    )
    driver = create_llm_driver(cfg)
    assert isinstance(driver, OpenAICompatibleDriver)
    assert driver.base_url == "http://localhost:11434/v1"
    assert driver.model_name == "qwen2.5:14b"


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_create_llm_driver_fails_fast_when_cloud_api_key_missing(provider: str) -> None:
    cfg = Settings(llm_provider=provider, llm_api_key="", llm_base_url="")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="LLM_API_KEY is required"):
        create_llm_driver(cfg)


def test_openai_request_body_disables_parallel_tool_calls(runtime: HarnessRuntime) -> None:
    driver = OpenAICompatibleDriver(api_key="", base_url="http://localhost:11434/v1", model="local-test")
    msgs = [
        MessageRecord(seq_no=1, role="system", content=SYSTEM_PROMPT, created_at="2026-12-21T00:00:00Z"),
        MessageRecord(seq_no=2, role="user", content="Check payment-api", created_at="2026-12-21T00:00:01Z"),
    ]
    body = driver.build_request_body(messages=msgs, tools=runtime.registry.to_prompt_schemas())
    assert body["parallel_tool_calls"] is False
    assert len(body["tools"]) == 3


def test_anthropic_merges_consecutive_user_turns_avoiding_http_400() -> None:
    msgs = [
        MessageRecord(seq_no=1, role="system", content=SYSTEM_PROMPT, created_at="t1"),
        MessageRecord(seq_no=2, role="user", content="Check payment-api", created_at="t2"),
        MessageRecord(seq_no=3, role="user", content="[FORMAT_ERROR] Please retry.", created_at="t3"),
        MessageRecord(
            seq_no=4,
            role="assistant",
            content="Calling tool",
            tool_name="get_service_status",
            tool_call_id="toolu_1",
            tool_args={"service_name": "payment-api"},
            created_at="t4",
        ),
        MessageRecord(
            seq_no=5,
            role="tool",
            tool_name="get_service_status",
            tool_call_id="toolu_1",
            content='{"ok": true}',
            created_at="t5",
        ),
        MessageRecord(seq_no=6, role="user", content="[FORMAT_ERROR] Retry after tool.", created_at="t6"),
    ]
    system_text, anth_msgs = build_anthropic_messages(msgs)
    assert "Operations Assistant" in system_text
    # Strictly alternating user -> assistant -> user (no consecutive same-role turns)
    assert [m["role"] for m in anth_msgs] == ["user", "assistant", "user"]
    assert len(anth_msgs[0]["content"]) == 2
    assert len(anth_msgs[2]["content"]) == 2
    assert anth_msgs[2]["content"][0]["type"] == "tool_result"
    assert anth_msgs[2]["content"][1]["type"] == "text"


def test_gemini_payload_preserves_system_prompt(runtime: HarnessRuntime) -> None:
    msgs = [
        MessageRecord(seq_no=1, role="system", content=SYSTEM_PROMPT, created_at="t1"),
        MessageRecord(seq_no=2, role="user", content="Check auth-service", created_at="t2"),
    ]
    payload = build_gemini_payload(msgs, runtime.registry.to_prompt_schemas())
    sys_txt = payload["systemInstruction"]["parts"][0]["text"]
    assert SYSTEM_PROMPT in sys_txt
    assert "Available tools:" in sys_txt
    assert len(payload["contents"]) == 1
    assert payload["contents"][0]["role"] == "user"


@pytest.mark.asyncio
async def test_native_tool_driver_receives_native_repair_prompt(test_settings: Settings) -> None:
    seen_prompts: list[str] = []

    class NativeToolsFlakyDriver:
        provider_name = "openai"
        model_name = "gpt-4o-mini"
        response_mode = "native_tools"

        def __init__(self) -> None:
            self.calls = 0

        async def complete(self, *, messages: list[MessageRecord], tools: list[dict], step_idx: int) -> LLMResult:
            self.calls += 1
            if self.calls == 1:
                raise MalformedLLMResponseError("Malformed tool arguments JSON", raw_output="{bad")
            seen_prompts.append(messages[-1].content or "")
            return LLMResult(action=FinalAnswerAction(answer="Recovered natively."))

    rt = build_runtime(settings=test_settings, llm_override=NativeToolsFlakyDriver())
    detail = await rt.harness.start_run("Check auth-service")
    assert detail.run.status == RunStatus.COMPLETED
    assert len(seen_prompts) == 1
    assert "native tool calling" in seen_prompts[0]
    assert '{"action":"tool_call"' not in seen_prompts[0]


# ------------------------------------------------------------------
# Section C: End-to-end Secret Redaction across runs, messages & API
# ------------------------------------------------------------------


def test_secrets_in_objective_are_redacted_across_db_and_api(runtime: HarnessRuntime) -> None:
    api = create_app(runtime=runtime)
    client = TestClient(api)
    secret_key = "sk-proj-supersecretkey987654321"
    bearer = "Bearer eyJhbGciOiJIUzI1NiJ9.supersecrettoken123"

    resp = client.post(
        "/runs",
        json={"objective": f"Check auth-service status using {secret_key} and {bearer}"},
    )
    assert resp.status_code == 201
    run_id = resp.json()["run"]["id"]

    raw_get = json.dumps(client.get(f"/runs/{run_id}").json())
    raw_trace = json.dumps(client.get(f"/runs/{run_id}/trace").json())
    assert secret_key not in raw_get
    assert bearer not in raw_get
    assert secret_key not in raw_trace
    assert bearer not in raw_trace
    assert "[REDACTED]" in raw_get


# ------------------------------------------------------------------
# Section A & C: CLI eval isolation, subcommands, UX & Postman sync
# ------------------------------------------------------------------


def test_cli_eval_runs_isolated_without_touching_real_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_db = tmp_path / "real_ops.db"
    real_log = tmp_path / "real_traces.jsonl"
    monkeypatch.setenv("DATABASE_PATH", str(real_db))
    monkeypatch.setenv("TRACE_LOG_PATH", str(real_log))
    monkeypatch.setenv("DATASET_DIR", str(REPO_ROOT / "dataset"))

    runner = CliRunner()
    res = runner.invoke(cli_app, ["eval"])
    assert res.exit_code == 0, res.output
    assert "10/10 passed" in res.output
    # Critical: eval must NOT create or pollute the real DB or trace log
    assert not real_db.exists()
    assert not real_log.exists()


def test_cli_run_rejects_mutually_exclusive_auto_flags() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_app, ["run", "Check auth-service", "--auto-approve", "--auto-reject"])
    assert res.exit_code == 2
    assert "mutually exclusive" in res.output


def test_cli_approve_and_reject_subcommands_resolve_pending_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "cli_subcmd.db"
    log_path = tmp_path / "cli_subcmd.jsonl"
    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    monkeypatch.setenv("TRACE_LOG_PATH", str(log_path))
    monkeypatch.setenv("DATASET_DIR", str(REPO_ROOT / "dataset"))
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    # Create two WAITING_APPROVAL runs directly via harness
    import asyncio

    rt = build_runtime()
    r1 = asyncio.run(
        rt.harness.start_run("Investigate payment-api 503 outage, check runbook, and open P1 incident.")
    )
    r2 = asyncio.run(
        rt.harness.start_run("Check redis-cache memory issues using runbooks and open an appropriate incident.")
    )
    assert r1.run.status == RunStatus.WAITING_APPROVAL
    assert r2.run.status == RunStatus.WAITING_APPROVAL

    runner = CliRunner()
    res_apr = runner.invoke(cli_app, ["approve", r1.run.id, "--note", "Approved from subcommand"])
    assert res_apr.exit_code == 0, res_apr.output
    assert "INC-0001" in res_apr.output

    res_rej = runner.invoke(cli_app, ["reject", r2.run.id, "--note", "Rejected from subcommand"])
    assert res_rej.exit_code == 0, res_rej.output
    assert "REJECTED" in res_rej.output

    assert len(rt.repo.list_incidents()) == 1


def test_truncate_helper_adds_ellipsis_cleanly() -> None:
    assert _truncate("short", 10) == "short"
    out = _truncate("Investigate payment-api 503 outage and check the internal runbook carefully", 30)
    assert out.endswith("...")
    assert len(out) <= 30


def test_postman_collection_synced_with_report_scenarios() -> None:
    col = json.loads((REPO_ROOT / "docs" / "postman_collection.json").read_text(encoding="utf-8"))
    raw = json.dumps(col)
    assert "telemetry-collector" in raw
    assert "fraud-engine" in raw
    assert "nonexistent-service" in raw
    assert "[TEST_MALFORMED]" in raw
    assert "[TEST_LOOP]" in raw
    assert "[TEST_DUPLICATE_LOOP]" in raw


def test_cli_interactive_chat_leave_pending_then_approve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "chat.db"))
    monkeypatch.setenv("TRACE_LOG_PATH", str(tmp_path / "chat.jsonl"))
    monkeypatch.setenv("DATASET_DIR", str(REPO_ROOT / "dataset"))
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    runner = CliRunner()
    res = runner.invoke(cli_app, ["chat"], input="/demo 2\ns\n/approve\n/quit\n")
    assert res.exit_code == 0, res.output
    assert "HUMAN APPROVAL REQUIRED" in res.output
    assert "WAITING_APPROVAL" in res.output
    assert "INC-0001" in res.output
    assert "COMPLETED" in res.output


def test_cli_interactive_run_reject_with_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "run_rej.db"))
    monkeypatch.setenv("TRACE_LOG_PATH", str(tmp_path / "run_rej.jsonl"))
    monkeypatch.setenv("DATASET_DIR", str(REPO_ROOT / "dataset"))
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        ["run", "Investigate payment-api 503 outage, check runbook, and open P1 incident.", "--trace"],
        input="r\nMitigated manually by operator\n",
    )
    assert res.exit_code == 0, res.output
    assert "HUMAN APPROVAL REQUIRED" in res.output
    assert "REJECTED" in res.output
    assert "Mitigated manually by operator" in res.output
    assert "Execution Trace" in res.output


# ------------------------------------------------------------------
# Stress-Test Bug Regressions (5 production edge-case fixes)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_approve_at_max_steps_boundary_completes_cleanly_after_creating_incident(
    runtime: HarnessRuntime,
) -> None:
    # Step 0: get_service_status, Step 1: search_knowledge_base, Step 2: create_incident -> WAITING_APPROVAL
    paused = await runtime.harness.start_run(
        "Investigate payment-api 503 outage, check the internal runbook, and create a P1 incident if warranted.",
        max_steps=3,
    )
    assert paused.run.status == RunStatus.WAITING_APPROVAL
    assert paused.run.step_count == 2
    assert paused.pending_approval is not None

    # Approving executes step 2 -> step_count becomes 3 == max_steps; must COMPLETE cleanly (not FAILED_MAX_STEPS!)
    completed = await runtime.harness.approve_run(
        paused.run.id,
        approval_id=paused.pending_approval.id,
        decided_by="oncall-sre",
    )
    assert completed.run.status == RunStatus.COMPLETED
    assert completed.run.step_count == 3
    assert completed.run.error_code is None
    assert "INC-0001" in (completed.run.final_answer or "")
    assert len(runtime.repo.list_incidents()) == 1


def test_cli_demo_rejects_zero_and_negative_indices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "demo_bounds.db"
    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    monkeypatch.setenv("TRACE_LOG_PATH", str(tmp_path / "demo_bounds.jsonl"))
    monkeypatch.setenv("DATASET_DIR", str(REPO_ROOT / "dataset"))
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    runner = CliRunner()
    res = runner.invoke(cli_app, ["chat"], input="/demo 0\n/demo -2\n/demo 99\n/quit\n")
    assert res.exit_code == 0, res.output
    assert res.output.count("Usage: /demo <1-10>") == 3
    # Confirm no runs were accidentally triggered by negative wraparound
    rt = build_runtime()
    assert rt.repo.list_runs() == []


def test_gemini_uses_header_not_url_and_error_message_redacts_keys(runtime: HarnessRuntime) -> None:
    from ops_harness.llm import GeminiDriver
    from ops_harness.security import redact_text

    fake_key = "AIzaSyDummySecretKey1234567890ABCDEF"
    drv = GeminiDriver(api_key=fake_key, model="gemini-2.0-flash")
    msgs = [
        MessageRecord(seq_no=1, role="system", content=SYSTEM_PROMPT, created_at="t1"),
        MessageRecord(seq_no=2, role="user", content="Check auth-service", created_at="t2"),
    ]
    url, headers, _payload = drv.build_request(messages=msgs, tools=runtime.registry.to_prompt_schemas())
    assert fake_key not in url
    assert "?key=" not in url
    assert headers["x-goog-api-key"] == fake_key

    # Even if an upstream exception string somehow contains ?key= or AIza..., redact_text & update_run scrub it
    raw_err = f"Client error '429 Too Many Requests' for url 'https://example.com/v1?key={fake_key}&foo=bar'"
    assert fake_key not in redact_text(raw_err)
    assert "[REDACTED]" in redact_text(raw_err)

    run = runtime.repo.create_run(
        objective="Test error redaction",
        provider="gemini",
        model="gemini-2.0-flash",
        max_steps=4,
        max_duration_sec=10.0,
    )
    updated = runtime.repo.update_run(run.id, status=RunStatus.FAILED_ERROR, error_message=raw_err)
    assert updated.error_message is not None
    assert fake_key not in updated.error_message
    assert "[REDACTED]" in updated.error_message


@pytest.mark.asyncio
async def test_sqlite_repository_self_heals_when_db_and_logs_deleted_mid_session(runtime: HarnessRuntime) -> None:
    import shutil

    r1 = await runtime.harness.start_run("Check auth-service status.")
    assert r1.run.status == RunStatus.COMPLETED

    # Delete SQLite DB file and trace log directory while runtime is alive
    runtime.settings.database_path.unlink()
    if runtime.settings.trace_log_path.parent.exists():
        shutil.rmtree(runtime.settings.trace_log_path.parent)

    # Next queries and runs must self-heal seamlessly instead of crashing with `no such table: runs`
    assert runtime.repo.list_runs() == []
    r2 = await runtime.harness.start_run("Check auth-service status.")
    assert r2.run.status == RunStatus.COMPLETED
    assert runtime.settings.trace_log_path.exists()


@pytest.mark.asyncio
async def test_kb_catalog_discovery_handles_english_and_vietnamese_overview_queries(runtime: HarnessRuntime) -> None:
    for q in ("all runbooks", "list documents", "tài liệu hiện có", "hiện tại có những tài liệu nào?"):
        mode, hits = await runtime.retriever.search(q, top_k=5)
        assert mode == "bm25"
        assert len(hits) == 5
        assert hits[0].doc_id == "KB-001"
        assert hits[0].section == "Catalog"

    # Specific operational queries must still route through BM25, not the catalog shortcut
    _, specific_hits = await runtime.retriever.search("runbook payment-api 503", top_k=3)
    assert specific_hits
    assert specific_hits[0].section != "Catalog"
    assert specific_hits[0].doc_id == "KB-001"


def test_cli_kb_slash_command_lists_catalog_and_searches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "kb_cmd.db"))
    monkeypatch.setenv("TRACE_LOG_PATH", str(tmp_path / "kb_cmd.jsonl"))
    monkeypatch.setenv("DATASET_DIR", str(REPO_ROOT / "dataset"))
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    runner = CliRunner()
    res = runner.invoke(cli_app, ["chat"], input="/kb\n/kb payment-api 503\n/quit\n")
    assert res.exit_code == 0, res.output
    assert "Knowledge Base Catalog (16 documents)" in res.output
    assert "KB-001" in res.output
    assert "KB-016" in res.output
    assert "KB Search (bm25)" in res.output
