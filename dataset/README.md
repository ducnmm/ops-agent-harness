---
license: mit
task_categories:
  - question-answering
  - text-retrieval
language:
  - en
tags:
  - agent-harness
  - operations-assistant
  - tool-use
  - rag
  - evaluation
pretty_name: Ops Agent Harness Mock Dataset
---

# Ops Agent Harness Mock Dataset

Public synthetic dataset created for evaluating an **Operations Assistant Agent Harness** (tool calling, local BM25/hybrid RAG retrieval, transient fault injection, human-in-the-loop incident approval, and execution limit guardrails).

## Dataset Files

| File | Rows | Purpose |
| :--- | ---: | :--- |
| `knowledge_base.jsonl` | 16 | Internal SRE runbooks, escalation policies (`P1`–`P4`), and diagnostic checklists indexed by `search_knowledge_base(query)` |
| `services.jsonl` | 10 | Service health snapshots (`tier-1`/`tier-2`, latency p99, error rate, active alerts, and deterministic `fault_mode` for retry/timeout testing) used by `get_service_status(service_name)` |
| `eval_scenarios.jsonl` | 10 | End-to-end test & evaluation scenarios covering happy-path diagnosis, approval/rejection gates, transient retry recovery, persistent timeout handling, malformed LLM responses, and loop limits |

## Schemas

### `knowledge_base.jsonl`
- `doc_id` (string): Unique document identifier (`KB-001`..`KB-016`)
- `title` (string): Runbook or policy title
- `category` (string): `runbook` | `policy` | `guide`
- `service` (string): Target service name or `global`
- `tags` (list[string]): Search metadata tags
- `content` (string): Structured Markdown sections (`Symptoms`, `Remediation`, `Escalation Policy`)

### `services.jsonl`
- `service_name` (string): Service slug
- `tier` (string): `tier-1` | `tier-2`
- `status` (string): `healthy` | `degraded` | `down`
- `latency_p99_ms` (int), `error_rate_pct` (float), `region` (string)
- `active_alerts` (list[string]), `last_deploy` (string)
- `fault_mode` (string): `none` | `transient_once` | `timeout_always`

### `eval_scenarios.jsonl`
- `scenario_id`, `name`, `objective`, `expected_final_status`, `expects_approval`, `expected_tools`
