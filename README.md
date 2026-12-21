# π ops-harness — Operations Assistant Agent Harness

A production-oriented **Agent Harness** for an Operations Assistant inspired by [`pi` CLI](https://github.com/badlogic/pi-mono)'s framework-free architecture: **Typed Tools → Event-Driven Agent Loop → Persistent Pausable State Machine**.

One shared core (`AgentHarness`) powers two interfaces:
1. **FastAPI REST API** — async lifecycle (`POST /runs`, `GET /runs/{id}`, `/approve`, `/reject`, `/trace`, `/incidents`) + **Postman v2.1 collection**.
2. **`pi`-Style Interactive Rich CLI** — live colored event timeline, formatted tool calls, bordered human-approval cards, `/kb` catalog search, `/trace` tree inspector, and an offline evaluation scorecard.

---

## Architecture at a Glance

```mermaid
flowchart LR
    User["Operator / Client<br/>(Rich CLI or REST API)"] --> Core

    subgraph Core["AgentHarness Core Loop"]
        Loop["State Machine & Guards<br/>(max_steps · timeout · dedup · repair)"]
        Gate["Human Approval Gate<br/>(create_incident lock)"]
        Exec["ToolExecutor<br/>(Pydantic I/O · timeout · retry)"]
        Loop -->|"read-only tool"| Exec
        Loop -->|"requires_approval=True"| Gate
        Gate -->|"APPROVED (atomic lock)"| Exec
    end

    Loop <-->|"typed actions"| LLM["Pluggable LLM Drivers<br/>(Mock · OpenAI/Ollama · Anthropic · Gemini)"]
    Exec --> T1["get_service_status<br/>(services.jsonl + faults)"]
    Exec --> T2["search_knowledge_base<br/>(Local BM25 / Hybrid RRF)"]
    Exec --> T3["create_incident<br/>(idempotent + approval_id check)"]
    Core --> DB[("SQLite DB<br/>runs · messages · approvals<br/>trace_events · mock_incidents")]
    Core --> Log["JSONL Audit Traces<br/>(secret-redacted)"]
```

### Run Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> RUNNING : POST /runs or CLI prompt
    RUNNING --> COMPLETED : Final answer (or approved tool hits max_steps)
    RUNNING --> WAITING_APPROVAL : Proposes create_incident (args locked in SQLite)
    WAITING_APPROVAL --> RUNNING : Operator APPROVES (atomic lock)
    WAITING_APPROVAL --> REJECTED : Operator REJECTS (0 side effects)
    RUNNING --> FAILED_MAX_STEPS : step_count >= max_steps
    RUNNING --> TIMED_OUT : elapsed > max_duration_sec
    RUNNING --> FAILED_LOOP_DETECTED : duplicate consecutive tool call
    RUNNING --> FAILED_MALFORMED : malformed LLM output > budget
```

---

## Key Capabilities

- **Pluggable LLM–Tool Loop:** Supports **OpenAI-compatible** APIs (OpenAI, DeepSeek, OpenRouter, local **Ollama / vLLM** without API key), **Anthropic Claude**, **Google Gemini** (`x-goog-api-key` header), and a deterministic **zero-key `mock` driver**.
- **Local BM25 + Optional Hybrid RRF RAG (`search_knowledge_base`):** Indexes 16 internal SRE runbooks (`dataset/knowledge_base.jsonl`, 38 `## Heading` chunks) via pure-Python BM25 with catalog discovery (`all runbooks` / Vietnamese queries) and optional dense vector RRF (`EMBEDDING_API_KEY`).
- **Strict Input & Output Validation:** Pydantic v2 (`extra="forbid"`) validates both LLM arguments and tool return payloads inside `ToolExecutor`.
- **Fault Tolerance & Self-Repair:** Per-tool timeouts, bounded exponential backoff + jitter retries for transient errors only (permanent errors fail fast), structured validation feedback, and malformed-JSON self-repair capped at `MAX_MALFORMED_RETRIES` (fail-closed).
- **Infinite-Loop Guards:** Independent `max_steps`, `max_duration_sec`, and consecutive duplicate `(tool_name, args)` detectors.
- **Human-in-the-Loop Approval Gate (`create_incident`):** Freezes validated arguments + SHA-256 `idempotency_key` in SQLite, pauses in `WAITING_APPROVAL`, survives restarts, atomically blocks race-condition double approvals (`409 Conflict`), and defends at tool-execution layer against unapproved calls.
- **Observability & Security:** Every transition persists a typed `TraceEventRecord` to SQLite (`trace_events`) and JSONL (`logs/traces.jsonl`), with automatic secret redaction across objectives, tool outputs, errors, and traces.

---

## Quickstart

### 1. Install

**Option A — with `uv` (recommended):**

```bash
uv sync --extra dev
```

**Option B — with standard Python `venv` + `pip`:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

*(With an activated virtualenv, run `ops-harness` and `pytest -v` directly without the `uv run` prefix.)*

### 2. Configure LLM (Optional)

Works immediately out of the box with `LLM_PROVIDER=mock` (no API key needed). To connect a real LLM, copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Example — **Local Ollama (`qwen2.5:7b`, no API key required):**

```env
LLM_PROVIDER=openai
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen2.5:7b
LLM_TIMEOUT_SEC=60.0
DEFAULT_MAX_DURATION_SEC=90.0
```

Or use cloud providers by setting `LLM_PROVIDER=openai|anthropic|gemini` + `LLM_API_KEY` + `LLM_MODEL`.

### 3. Run the Interactive `pi`-Style CLI

```bash
uv run ops-harness
```

Built-in slash commands: `/scenarios`, `/demo <1-10>`, `/kb [query]`, `/services`, `/tools`, `/runs`, `/approve [run_id]`, `/reject [run_id]`, `/trace [run_id]`, `/incidents`, `/help`, `/quit`.

Single-shot CLI examples:

```bash
# Interactive approval gate + execution trace tree
uv run ops-harness run "Investigate payment-api 503 outage, check runbook, and open P1 incident." --trace

# Approve or reject a run previously left in WAITING_APPROVAL
uv run ops-harness approve <run_id> --note "Verified P1 impact"
uv run ops-harness reject <run_id> --note "Already mitigated"

# Non-interactive demo (auto-approve or auto-reject)
uv run ops-harness run "Check redis-cache memory issues and open an incident." --auto-reject --trace

# Run all 10 offline evaluation scenarios in an isolated temporary DB (real DB untouched)
uv run ops-harness eval
```

### 4. Run the FastAPI Server & Postman Collection

```bash
uv run ops-harness serve --host 127.0.0.1 --port 8000
```

- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- Import [`docs/postman_collection.json`](docs/postman_collection.json) into Postman (`base_url` defaults to `http://127.0.0.1:8000`). Collection scripts auto-capture `run_id` and `approval_id`.

### 5. Run the Automated Test Suite (45 tests)

```bash
uv run pytest -v
```

All **45 unit & integration tests** run 100% offline in ~2.4s using isolated temporary SQLite databases, covering:
- Happy-path diagnosis, BM25 RAG & catalog discovery, SQLite self-healing, secret redaction across DB/API/traces
- Approval pause/resume across simulated restarts, `max_steps` approval boundary, rejection, race-condition `409 Conflict` idempotency, defense-in-depth tool gate
- Transient retries (`fraud-engine`), persistent timeouts (`telemetry-collector`), non-retryable errors (`nonexistent-service`), invalid input/output validation, malformed LLM self-repair & fail-closed
- Loop guards (`max_steps`, `max_duration_sec`, duplicate tool calls), OpenAI/Ollama/Anthropic/Gemini provider adapters, FastAPI lifecycle & interactive Rich CLI prompts

---

## Project Structure

```text
ops-agent-harness/
├── src/ops_harness/
│   ├── core/harness.py        # Event-driven AgentHarness loop & pausable state machine
│   ├── tools/                 # Typed ToolRegistry, ToolExecutor (validation/retry/timeout), 3 mock tools
│   ├── rag/retriever.py       # Markdown section chunker + Local BM25 + optional Hybrid RRF
│   ├── llm/                   # Mock/Scripted drivers + OpenAI/Ollama, Anthropic, Gemini adapters
│   ├── storage/               # SQLite schema.sql (5 tables) + atomic SQLiteRepository
│   ├── api/app.py             # FastAPI REST API (10 endpoints)
│   ├── cli/main.py            # pi-inspired Rich CLI (chat, run, approve, reject, trace, serve, eval)
│   ├── config.py              # Pydantic Settings (.env loader)
│   ├── models.py              # Strict Pydantic v2 contracts & enums
│   ├── security.py            # Secret redaction helpers
│   └── factory.py             # Runtime wiring (DB, RAG, tools, LLM, harness)
├── dataset/                   # HuggingFace-ready mock dataset (16 runbooks, 10 services, 10 evals)
├── docs/
│   ├── ARCHITECTURE_REPORT.md # Full architecture report (User Stories, ER/Sequence diagrams, env vars, roadmap)
│   └── postman_collection.json# Postman v2.1 collection with auto-capture test scripts
└── tests/                     # 45 pytest tests (success, approval, failures/retries, limits, API/CLI, regressions)
```

---

## API Reference

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Runtime health, active LLM provider, indexed KB chunk count, loaded tools |
| `GET /tools` | JSON schemas & safety policies (`requires_approval`) for registered tools |
| `GET /services` | Available mock services from `dataset/services.jsonl` |
| `POST /runs` | Start an agent run (`201` if finished, `202` if `WAITING_APPROVAL`) |
| `GET /runs` | List recent persisted runs |
| `GET /runs/{run_id}` | Full run state, execution history (`messages`), and `pending_approval` |
| `POST /runs/{run_id}/approve` | Atomically approve locked `create_incident` args and resume execution |
| `POST /runs/{run_id}/reject` | Atomically reject `create_incident` without creating side effects |
| `GET /runs/{run_id}/trace` | Ordered `trace_events` timeline and aggregate latency |
| `GET /incidents` | Inspect mock incidents created after human approval |

---

## Documentation & Deliverables

- **Presentation Deck (Canva Public View-Only):** [Ops Agent Harness — Architecture & Technical Report](https://www.canva.com/design/DAHeXXUCfu8/OOHHkYmmdgX90pqP8Zd-mQ/view)
- **Full Architecture & Design Report (Markdown):** [`docs/ARCHITECTURE_REPORT.md`](docs/ARCHITECTURE_REPORT.md) (User Stories, Sequence & ER diagrams, RAG, Tech Stack, all Environment Variables, Limitations & Future Improvements)
- **Postman Collection (v2.1):** [`docs/postman_collection.json`](docs/postman_collection.json)
- **Environment Template:** [`.env.example`](.env.example)
- **Mock Dataset (Public HuggingFace):** [ducnmm/ops-agent-harness-mock-dataset](https://huggingface.co/datasets/ducnmm/ops-agent-harness-mock-dataset) (mirrored in [`dataset/`](dataset/): `knowledge_base.jsonl`, `services.jsonl`, `eval_scenarios.jsonl`, and [`dataset/README.md`](dataset/README.md))
