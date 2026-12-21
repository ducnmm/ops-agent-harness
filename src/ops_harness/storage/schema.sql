-- Relational schema for Ops Agent Harness (SQLite default; PostgreSQL-compatible types/constraints)
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    objective TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN (
        'PENDING',
        'RUNNING',
        'WAITING_APPROVAL',
        'COMPLETED',
        'REJECTED',
        'FAILED_MAX_STEPS',
        'TIMED_OUT',
        'FAILED_LOOP_DETECTED',
        'FAILED_MALFORMED',
        'FAILED_ERROR'
    )),
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    step_count INTEGER NOT NULL DEFAULT 0,
    malformed_count INTEGER NOT NULL DEFAULT 0,
    max_steps INTEGER NOT NULL DEFAULT 8,
    max_duration_sec REAL NOT NULL DEFAULT 30.0,
    final_answer TEXT,
    error_code TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    seq_no INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant', 'tool')),
    content TEXT,
    tool_name TEXT,
    tool_call_id TEXT,
    tool_args_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE,
    UNIQUE (run_id, seq_no)
);

CREATE INDEX IF NOT EXISTS idx_messages_run_seq ON messages (run_id, seq_no);

CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    tool_call_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    args_json TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED')),
    decided_by TEXT,
    decision_note TEXT,
    decided_at TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_approvals_run_status ON approvals (run_id, status);

CREATE TABLE IF NOT EXISTS trace_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    seq_no INTEGER NOT NULL,
    step_idx INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    tool_name TEXT,
    status TEXT,
    attempt INTEGER NOT NULL DEFAULT 1,
    latency_ms REAL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE,
    UNIQUE (run_id, seq_no)
);

CREATE INDEX IF NOT EXISTS idx_trace_run_seq ON trace_events (run_id, seq_no);

CREATE TABLE IF NOT EXISTS mock_incidents (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    approval_id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('P1', 'P2', 'P3', 'P4')),
    status TEXT NOT NULL DEFAULT 'OPEN',
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE,
    FOREIGN KEY (approval_id) REFERENCES approvals(id) ON DELETE CASCADE
);
