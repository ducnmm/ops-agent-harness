from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ops_harness.config import Settings, load_settings
from ops_harness.core import AgentHarness
from ops_harness.llm import LLMDriver, create_llm_driver
from ops_harness.rag import KnowledgeBaseRetriever
from ops_harness.storage import SQLiteRepository
from ops_harness.tools import ToolExecutor, ToolRegistry, build_default_tool_registry
from ops_harness.tools.mock_tools import MockServiceCatalog


@dataclass
class HarnessRuntime:
    settings: Settings
    repo: SQLiteRepository
    retriever: KnowledgeBaseRetriever
    service_catalog: MockServiceCatalog
    registry: ToolRegistry
    executor: ToolExecutor
    llm: LLMDriver
    harness: AgentHarness


def resolve_dataset_dir(settings: Settings) -> Path:
    if settings.dataset_dir.exists():
        return settings.dataset_dir
    # Fallback relative to repository root when invoked from another cwd
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / "dataset"
    if candidate.exists():
        return candidate
    return settings.dataset_dir


def build_runtime(
    settings: Settings | None = None,
    *,
    llm_override: LLMDriver | None = None,
    service_timeout_sleep_sec: float = 10.0,
) -> HarnessRuntime:
    cfg = settings or load_settings()
    ds_dir = resolve_dataset_dir(cfg)

    repo = SQLiteRepository(db_path=cfg.database_path, trace_log_path=cfg.trace_log_path)
    retriever = KnowledgeBaseRetriever(
        kb_path=ds_dir / "knowledge_base.jsonl",
        embedding_api_key=cfg.embedding_api_key,
        embedding_base_url=cfg.embedding_base_url,
        embedding_model=cfg.embedding_model,
    )
    catalog = MockServiceCatalog(
        services_path=ds_dir / "services.jsonl",
        timeout_sleep_sec=service_timeout_sleep_sec,
    )
    registry = build_default_tool_registry(
        retriever=retriever,
        service_catalog=catalog,
        repo=repo,
        service_timeout_sec=cfg.tool_timeout_sec,
    )
    executor = ToolExecutor(
        default_timeout_sec=cfg.tool_timeout_sec,
        max_retries=cfg.tool_max_retries,
        base_delay_sec=cfg.tool_retry_base_delay_sec,
    )
    llm = llm_override or create_llm_driver(cfg)
    harness = AgentHarness(
        settings=cfg,
        repo=repo,
        registry=registry,
        executor=executor,
        llm=llm,
    )
    return HarnessRuntime(
        settings=cfg,
        repo=repo,
        retriever=retriever,
        service_catalog=catalog,
        registry=registry,
        executor=executor,
        llm=llm,
        harness=harness,
    )
