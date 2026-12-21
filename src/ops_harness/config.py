from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed environment configuration for Ops Agent Harness."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    llm_provider: Literal["mock", "openai", "anthropic", "gemini"] = "mock"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = ""
    llm_timeout_sec: float = Field(default=20.0, gt=0)

    # Optional embeddings for hybrid RAG (gracefully falls back to pure BM25)
    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"

    # Storage & data paths
    database_path: Path = Path("./ops_harness.db")
    trace_log_path: Path = Path("./logs/traces.jsonl")
    dataset_dir: Path = Path("./dataset")

    # Guardrails & reliability controls
    default_max_steps: int = Field(default=8, ge=1, le=50)
    default_max_duration_sec: float = Field(default=30.0, gt=0, le=300)
    max_duplicate_tool_calls: int = Field(default=2, ge=1, le=10)
    max_malformed_retries: int = Field(default=2, ge=0, le=5)
    tool_timeout_sec: float = Field(default=5.0, gt=0, le=60)
    tool_max_retries: int = Field(default=2, ge=0, le=5)
    tool_retry_base_delay_sec: float = Field(default=0.15, ge=0.0, le=5.0)

    # API server
    api_host: str = "127.0.0.1"
    api_port: int = 8000


def load_settings() -> Settings:
    return Settings()
