from __future__ import annotations

from pathlib import Path

import pytest

from ops_harness.config import Settings
from ops_harness.factory import HarnessRuntime, build_runtime
from ops_harness.llm import LLMDriver

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="mock",
        llm_api_key="",
        database_path=tmp_path / "test_harness.db",
        trace_log_path=tmp_path / "traces.jsonl",
        dataset_dir=REPO_ROOT / "dataset",
        default_max_steps=8,
        default_max_duration_sec=10.0,
        max_duplicate_tool_calls=2,
        max_malformed_retries=2,
        tool_timeout_sec=0.15,
        tool_max_retries=2,
        tool_retry_base_delay_sec=0.01,
    )


@pytest.fixture()
def runtime(test_settings: Settings) -> HarnessRuntime:
    return build_runtime(settings=test_settings, service_timeout_sleep_sec=0.6)


def make_runtime_with_llm(test_settings: Settings, llm: LLMDriver) -> HarnessRuntime:
    return build_runtime(settings=test_settings, llm_override=llm, service_timeout_sleep_sec=0.6)
