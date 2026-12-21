# Ops Agent Harness — Technical Architecture & Design Report

## 1. Executive Summary & Design Philosophy

**Goal:** Build a reliable, auditable **Agent Harness** for an Operations Assistant that orchestrates an LLM–tool execution loop across three mock tools (`search_knowledge_base`, `get_service_status`, `create_incident`) with strict validation, fault tolerance, execution limits, observability, and mandatory human approval before creating incidents.

**Architectural Choice (`pi`-Inspired Minimal Harness):**
Rather than wrapping an opaque agent framework (e.g., LangChain/CrewAI) where retry semantics, state serialization, and approval hooks are difficult to reason about, this harness adopts a clean three-layer design inspired by `pi`:

1. **Typed Tool Registry & Executor:** Every tool explicitly declares Pydantic v2 input/output schemas, timeout budget, retryability flag, and `requires_approval` policy.
2. **Event-Driven Core Loop (`AgentHarness`):** Every transition emits a typed `TraceEventRecord`. The exact same event stream drives SQLite persistence, JSONL structured logging, live Rich CLI rendering, and automated `pytest` assertions.
3. **Resumable State Machine:** All state (`runs`, `messages`, `approvals`, `trace_events`, `mock_incidents`) lives in SQLite (using PostgreSQL-compatible DDL), enabling clean `WAITING_APPROVAL` pause/resume even across server restarts.

Both the **FastAPI REST API** (for Postman / external clients) and the **Interactive Rich CLI** wrap the exact same `AgentHarness` core.

---

## 2. User Stories

1. **US-1 (Read-Only Triage & Grounded RAG):** As an Ops Engineer, I submit an objective via API or CLI to inspect a service's live status and search internal SRE runbooks so I receive an actionable, citation-backed diagnosis (`KB-001`..`KB-016`).
2. **US-2 (Human-in-the-Loop Incident Gate):** As an Ops Engineer, whenever the agent proposes `create_incident`, execution must pause in `WAITING_APPROVAL` displaying locked parameters (`title`, `description`, `severity`) so I can explicitly approve or reject—with atomic idempotency preventing duplicate incidents.
3. **US-3 (Fault Tolerance & Loop Safety):** As a Platform Engineer, the harness must recover from transient tool errors via bounded retries, gracefully handle permanent errors and timeouts, self-repair malformed LLM JSON up to a strict budget (then fail closed), and halt runaway loops via step, wall-clock, and duplicate-call guards.
4. **US-4 (Execution Observability):** As an SRE Lead, I need a complete ordered trace (`GET /runs/{id}/trace` and JSONL log) capturing every LLM turn, tool call, retry attempt, approval decision, and latency with secrets automatically redacted.

---

## 3. System Architecture & Execution Flows

### 3.1 High-Level Component Architecture

```mermaid
flowchart LR
    Op["Operator / Client<br/>(Rich CLI · FastAPI / Postman)"] --> Harness

    subgraph Harness["AgentHarness Core (src/ops_harness/core/harness.py)"]
        Loop["Event-Driven Loop<br/>(max_steps · timeout · dedup · repair)"]
        Gate["Approval Gate<br/>(locks args + SHA-256 key)"]
        Exec["ToolExecutor<br/>(Pydantic I/O · timeout · retry)"]
        Loop -->|"read-only tool"| Exec
        Loop -->|"requires_approval=True"| Gate
        Gate -->|"atomic APPROVED"| Exec
    end

    Loop <--> LLM["LLM Drivers<br/>(Mock · OpenAI/Ollama · Anthropic · Gemini)"]
    Exec --> KB["search_knowledge_base<br/>(BM25 / Hybrid RRF)"]
    Exec --> SVC["get_service_status<br/>(services.jsonl + fault_mode)"]
    Exec --> INC["create_incident<br/>(idempotent + approval_id check)"]
    Harness --> DB[("SQLite DB<br/>5 normalized tables")]
    Harness --> Trace["logs/traces.jsonl<br/>(secret-redacted)"]
```

### 3.2 Run State Machine

```mermaid
stateDiagram-v2
    [*] --> RUNNING
    RUNNING --> COMPLETED : Final answer (or approved tool at step budget)
    RUNNING --> WAITING_APPROVAL : create_incident proposed
    WAITING_APPROVAL --> RUNNING : Approved (atomic SQL lock)
    WAITING_APPROVAL --> REJECTED : Rejected (0 side effects)
    RUNNING --> FAILED_MAX_STEPS : step_count >= max_steps
    RUNNING --> TIMED_OUT : elapsed > max_duration_sec
    RUNNING --> FAILED_LOOP_DETECTED : duplicate consecutive call
    RUNNING --> FAILED_MALFORMED : malformed output > budget
```

### 3.3 Happy Path with Approval Pause & Resume

```mermaid
sequenceDiagram
    actor Operator as Operator (API / CLI)
    participant Harness as AgentHarness
    participant DB as SQLite DB
    participant LLM as LLM Driver
    participant Tools as Mock Tools (RAG / Status / Incident)

    Operator->>Harness: POST /runs (objective)
    Harness->>DB: INSERT run (RUNNING) + user message + run_started
    Harness->>LLM: complete(messages, tool_schemas)
    LLM-->>Harness: tool_call: get_service_status("payment-api")
    Harness->>Tools: validate input -> execute (timeout + retry) -> validate output
    Tools-->>Harness: status=DOWN, err=18.4%, alerts=[503, DB pool]
    Harness->>DB: append tool message + tool_executed trace

    Harness->>LLM: complete(messages, tool_schemas)
    LLM-->>Harness: tool_call: search_knowledge_base("payment-api 503 ...")
    Harness->>Tools: Local BM25 RAG search on dataset/knowledge_base.jsonl
    Tools-->>Harness: KB-001 (P1 escalation policy) + scores
    Harness->>DB: append tool message + tool_executed trace

    Harness->>LLM: complete(messages, tool_schemas)
    LLM-->>Harness: tool_call: create_incident(title, description, severity="P1")
    Harness->>Harness: Pydantic validate args -> policy requires_approval=True
    Harness->>DB: INSERT approvals (PENDING, locked args, idempotency_key)
    Harness->>DB: UPDATE run = WAITING_APPROVAL + emit approval_requested
    Harness-->>Operator: HTTP 202 WAITING_APPROVAL (run_id, approval_id, preview)

    Operator->>Harness: POST /runs/{id}/approve (approval_id, decided_by)
    Harness->>DB: Atomic UPDATE approvals PENDING -> APPROVED
    Harness->>Tools: execute create_incident(locked_args, approval_id)
    Tools->>DB: idempotent INSERT mock_incidents (INC-0001)
    Tools-->>Harness: incident_id=INC-0001
    Harness->>LLM: resume loop -> generate final summary
    LLM-->>Harness: final_answer citing KB-001 & INC-0001
    Harness->>DB: UPDATE run = COMPLETED + emit run_completed
    Harness-->>Operator: HTTP 200 COMPLETED
```

### 3.4 Failure Handling & Safety Guardrails

| Failure Class | Harness Behavior | Terminal / Recovery Outcome |
| :--- | :--- | :--- |
| **Transient tool error / timeout** (`TransientToolError`, `asyncio.TimeoutError`) | Bounded retries (`TOOL_MAX_RETRIES=2`) with exponential backoff + random jitter; emits `tool_retry` per attempt | Recovers transparently if retry succeeds; otherwise feeds structured `{ok: false, error_code}` back to LLM |
| **Permanent tool error** (`SERVICE_NOT_FOUND`) | `PermanentToolError` bypasses retries immediately (`attempt=1`) | Structured error returned to LLM so it reports accurately without wasting latency |
| **Invalid tool input / unknown tool** | Pydantic v2 (`extra="forbid"`) catches bad args or unregistered tool names before execution | Emits `tool_validation_failed`, returns explicit validation error so LLM self-corrects |
| **Invalid tool output** | Pydantic v2 validates tool return payload against `output_model` | Emits `tool_output_invalid`, prevents corrupt data from polluting LLM context |
| **Malformed LLM response** | `parse_raw_llm_output` rejects broken JSON / invalid action envelope | Emits `llm_malformed`, injects `[FORMAT_ERROR]` self-repair prompt up to `MAX_MALFORMED_RETRIES=2`, then **fails closed** (`FAILED_MALFORMED`) |
| **Infinite / runaway loops** | Checks `step_count >= max_steps`, `elapsed > max_duration_sec`, and consecutive duplicate `(tool_name, args)` | Emits `limit_reached` + `run_failed` with status `FAILED_MAX_STEPS`, `TIMED_OUT`, or `FAILED_LOOP_DETECTED` |
| **Duplicate approval / race condition** | Atomic SQL `UPDATE ... WHERE id=? AND status='PENDING'` + `UNIQUE` constraint on `idempotency_key` & `mock_incidents.approval_id` | Second approval fails cleanly with `409 Conflict`; guaranteed at-most-once incident creation |

---

## 4. Database Design

Five normalized relational tables implemented in SQLite (`src/ops_harness/storage/schema.sql`) with standard `CHECK`, `FOREIGN KEY`, and `UNIQUE` constraints for seamless migration to PostgreSQL:

```mermaid
erDiagram
    runs ||--o{ messages : "has ordered history"
    runs ||--o{ approvals : "pauses for"
    runs ||--o{ trace_events : "emits"
    runs ||--o{ mock_incidents : "creates"
    approvals ||--o| mock_incidents : "authorizes (1:1 unique)"

    runs {
        TEXT id PK
        TEXT objective
        TEXT status "CHECK enum (10 states)"
        TEXT provider
        TEXT model
        INTEGER step_count
        INTEGER malformed_count
        INTEGER max_steps
        REAL max_duration_sec
        TEXT final_answer
        TEXT error_code
        TEXT created_at
        TEXT completed_at
    }

    messages {
        INTEGER id PK
        TEXT run_id FK
        INTEGER seq_no "UNIQUE(run_id, seq_no)"
        TEXT role "system|user|assistant|tool"
        TEXT content
        TEXT tool_name
        TEXT tool_call_id
        TEXT tool_args_json
        TEXT created_at
    }

    approvals {
        TEXT id PK
        TEXT run_id FK
        TEXT tool_call_id
        TEXT tool_name
        TEXT args_json "locked validated args"
        TEXT idempotency_key "UNIQUE"
        TEXT status "PENDING|APPROVED|REJECTED"
        TEXT decided_by
        TEXT decision_note
        TEXT decided_at
    }

    trace_events {
        INTEGER id PK
        TEXT run_id FK
        INTEGER seq_no "UNIQUE(run_id, seq_no)"
        INTEGER step_idx
        TEXT event_type
        TEXT tool_name
        TEXT status
        INTEGER attempt
        REAL latency_ms
        TEXT payload_json "secret-redacted"
        TEXT created_at
    }

    mock_incidents {
        TEXT id PK
        TEXT run_id FK
        TEXT approval_id "FK UNIQUE"
        TEXT title
        TEXT description
        TEXT severity "P1|P2|P3|P4"
        TEXT status "OPEN"
        TEXT created_at
    }
```

---

## 5. Knowledge Base Retrieval (Local BM25 + Optional Hybrid RRF RAG)

- **Chunking:** Documents in `dataset/knowledge_base.jsonl` (16 internal SRE runbooks & policies) are split by `## Heading` sections and enriched with document title, service slug, and tags.
- **Default Retrieval (`bm25`):** Pure-Python Okapi BM25 (`k1=1.5, b=0.75`) with hyphenated slug splitting (`payment-api` → `payment-api`, `payment`, `api`). Runs in < 5ms with zero external dependencies, making unit tests and grading 100% deterministic.
- **Optional Hybrid Retrieval (`hybrid_rrf`):** When `EMBEDDING_API_KEY` is configured, combines BM25 and dense cosine similarity via Reciprocal Rank Fusion (`k=60`), gracefully falling back to BM25 if the embedding endpoint is unavailable.

---

## 6. Technology Stack

| Layer | Choice | Rationale |
| :--- | :--- | :--- |
| **Language** | Python 3.11+ (`uv`) | Fast async ergonomics, matches enterprise AI backend ecosystems, deterministic dependency locking |
| **Validation & Config** | Pydantic v2 + `pydantic-settings` | Strict input/output schema validation (`extra="forbid"`) and typed `.env` parsing |
| **HTTP API** | FastAPI + Uvicorn | OpenAPI/Swagger generation, clean status codes (`201`, `202`, `404`, `409`), async support |
| **CLI UX** | Typer + Rich | `pi`-style live event stream, styled approval gate panel, trace tree inspector, eval scorecard |
| **LLM HTTP Client** | `httpx` (async) | Thin provider adapters (OpenAI-compatible, Anthropic, Gemini) with strict timeouts and zero heavy SDK lock-in |
| **Storage** | SQLite (PostgreSQL-ready DDL) | Zero setup for reviewers; atomic approval locking and restartable pause/resume |
| **Testing** | `pytest` + `pytest-asyncio` | Fast (< 2s), 100% offline test suite with isolated temporary databases |

---

## 7. Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `mock` | Active LLM backend: `mock`, `openai`, `anthropic`, or `gemini` |
| `LLM_API_KEY` | *(empty)* | Provider API key (not needed when `LLM_PROVIDER=mock`) |
| `LLM_MODEL` | `gpt-4o-mini` | Model identifier for real LLM providers |
| `LLM_BASE_URL` | *(empty)* | Optional OpenAI-compatible base URL (DeepSeek, OpenRouter, vLLM, Ollama) |
| `LLM_TIMEOUT_SEC` | `20.0` | Timeout per LLM HTTP request |
| `EMBEDDING_API_KEY` | *(empty)* | Optional key to enable Hybrid BM25 + Vector RRF search |
| `EMBEDDING_BASE_URL` | `https://api.openai.com/v1` | Embeddings API endpoint |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model name |
| `DATABASE_PATH` | `./ops_harness.db` | SQLite database file path |
| `TRACE_LOG_PATH` | `./logs/traces.jsonl` | Structured JSONL trace log destination |
| `DATASET_DIR` | `./dataset` | Directory holding `knowledge_base.jsonl`, `services.jsonl`, `eval_scenarios.jsonl` |
| `DEFAULT_MAX_STEPS` | `8` | Max agent loop iterations per run |
| `DEFAULT_MAX_DURATION_SEC` | `30.0` | Max wall-clock runtime per execution turn |
| `MAX_DUPLICATE_TOOL_CALLS` | `2` | Consecutive identical `(tool, args)` threshold before halting loop |
| `MAX_MALFORMED_RETRIES` | `2` | Max self-repair turns for malformed LLM output before failing closed |
| `TOOL_TIMEOUT_SEC` | `5.0` | Per-tool execution timeout |
| `TOOL_MAX_RETRIES` | `2` | Max retry attempts for transient/timeout tool failures |
| `TOOL_RETRY_BASE_DELAY_SEC` | `0.15` | Base exponential backoff delay (plus jitter) |
| `API_HOST` | `127.0.0.1` | Bind host for `ops-harness serve` |
| `API_PORT` | `8000` | Bind port for `ops-harness serve` |

---

## 8. Postman Collection & Verification

### 8.1 Postman Collection (`docs/postman_collection.json`)

Postman v2.1 collection exercising every flow in order:
1. `GET /health` & `GET /tools`
2. `POST /runs` — Read-only healthy service diagnosis (`201 COMPLETED`)
3. `POST /runs` — Payment-API P1 outage (`202 WAITING_APPROVAL`, auto-saves `run_id` & `approval_id`)
4. `GET /runs/{{run_id}}` — Inspect pending approval & execution history
5. `POST /runs/{{run_id}}/approve` — Approve & resume (`200 COMPLETED`, creates `INC-0001`)
6. `POST /runs/{{run_id}}/approve` (Idempotency Check) — Verifies `409 Conflict` & zero duplicate incidents
7. `GET /runs/{{run_id}}/trace` & `GET /incidents`
8. `POST /runs` + `POST /runs/{{reject_run_id}}/reject` — Rejection flow (`200 REJECTED`, zero incidents)
9. `POST /runs` — Transient retry recovery (`fraud-engine`), timeout handling (`telemetry-collector`), unknown service (`nonexistent-service`), malformed LLM (`FAILED_MALFORMED`), loop limit (`FAILED_MAX_STEPS`), and duplicate-call loop (`FAILED_LOOP_DETECTED`)

### 8.2 Verification Summary

- **Automated Test Suite (`uv run pytest -v`):** **45/45 passed** (~2.4s, 100% offline with isolated temp DBs), including concurrency/race-condition approval locking, secret redaction across DB/API/traces (`x-goog-api-key` header for Gemini), SQLite mid-session self-healing, `max_steps` approval boundary handling, and interactive CLI prompt flows.
- **Offline Evaluation Scorecard (`uv run ops-harness eval`):** **10/10 scenarios passed** verifying final status, approval gate behavior, severity, and tool calls without mutating production DB/log files.
- **Live Local-LLM Validation (`ollama` + `qwen2.5:7b`):** Verified end-to-end tool calling, retry recovery (`fraud-engine`), P1 approval pause/resume (`payment-api`), multilingual KB catalog discovery, and prompt-injection containment (injected `create_incident` blocked by the mandatory Approval Gate with 0 incidents created).

---

## 9. Limitations & Proposed Future Improvements

### Current Limitations
1. **Single-node SQLite concurrency:** SQLite works well for local development and single-worker prototypes, but high-concurrency multi-replica deployments require PostgreSQL with connection pooling and row-level locking (`SELECT ... FOR UPDATE`).
2. **Synchronous HTTP turn execution:** `POST /runs` executes the agent loop inline within the request lifecycle; very slow real LLM calls would benefit from background job execution with Server-Sent Events (SSE) streaming.
3. **In-memory BM25 index:** Fine for tens to thousands of runbook chunks, but large enterprise knowledge bases require persistent vector/full-text storage and incremental re-indexing.
4. **Static approval model:** Current approval checks rely on a caller-provided `decided_by` string rather than authenticated RBAC tokens or TTL expiration on stale pending approvals.
5. **Basic prompt-injection defenses:** Secret redaction and Pydantic schema validation constrain tool outputs/inputs, but untrusted KB or alert text could still attempt indirect prompt injection against real LLMs.

### Proposed Future Improvements
1. **MCP Client Adapter:** Replace static tool registration with a Model Context Protocol (MCP) client layer so enterprise tools (PagerDuty, Jira, Prometheus, Confluence) can be attached dynamically while preserving the exact same approval/retry/validation harness middleware.
2. **PostgreSQL + `pgvector` Hybrid RAG + Reranker:** Persist chunk embeddings alongside PostgreSQL full-text search (`tsvector`), combine via RRF, and add a cross-encoder reranker for higher precision on dense operational corpora.
3. **Async Worker Queue + SSE Streaming:** Offload long-running agent loops to background workers (Redis/Celery or Temporal/durable execution) and stream `trace_events` over SSE to web dashboards and Slack/Teams interactive approval buttons.
4. **OpenTelemetry (OTLP) Observability & Cost Budgets:** Export every `TraceEventRecord` as an OpenTelemetry span (`gen_ai.*` semantic conventions) and enforce per-run token and USD cost budgets alongside step/time limits.
5. **Hardened Security & Eval CI:** Add authenticated operator RBAC + approval TTL expiration, indirect prompt-injection guardrails (delimiter isolation + policy classifier), and an automated CI regression suite running LLM-as-a-judge groundedness checks against `eval_scenarios.jsonl`.
