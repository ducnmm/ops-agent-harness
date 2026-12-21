from __future__ import annotations

import pytest

from ops_harness.factory import HarnessRuntime


@pytest.mark.asyncio
async def test_bm25_ranks_payment_runbook_first(runtime: HarnessRuntime) -> None:
    mode, hits = await runtime.retriever.search("payment-api 503 connection pool exhausted", top_k=3)
    assert mode == "bm25"
    assert len(hits) >= 1
    assert hits[0].doc_id == "KB-001"
    assert hits[0].score > 0


@pytest.mark.asyncio
async def test_bm25_ranks_redis_oom_runbook_first(runtime: HarnessRuntime) -> None:
    mode, hits = await runtime.retriever.search("redis cache memory OOM key eviction", top_k=3)
    assert mode == "bm25"
    assert hits[0].doc_id == "KB-004"


@pytest.mark.asyncio
async def test_bm25_handles_unmatched_query_cleanly(runtime: HarnessRuntime) -> None:
    mode, hits = await runtime.retriever.search("zzzzquantumflobberwocky", top_k=3)
    assert mode == "bm25"
    assert hits == []
