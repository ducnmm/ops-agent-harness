from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ops_harness.models import (
    ApprovalRecord,
    ApprovalStatus,
    EventType,
    IncidentRecord,
    MessageRecord,
    RunRecord,
    RunStatus,
    Severity,
    TraceEventRecord,
)
from ops_harness.security import redact_payload, redact_text


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteRepository:
    """Thread-safe SQLite persistence layer for runs, messages, approvals, traces, and incidents."""

    def __init__(self, db_path: Path, trace_log_path: Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.trace_log_path = Path(trace_log_path) if trace_log_path else None
        self._lock = threading.RLock()
        self._ddl = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.trace_log_path:
            self.trace_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        needs_init = not self.db_path.exists() or self.db_path.stat().st_size == 0
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        if needs_init:
            conn.executescript(self._ddl)
        else:
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='runs'"
            ).fetchone()
            if row is None:
                conn.executescript(self._ddl)
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(self._ddl)

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    def create_run(
        self,
        *,
        objective: str,
        provider: str,
        model: str,
        max_steps: int,
        max_duration_sec: float,
    ) -> RunRecord:
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    id, objective, status, provider, model,
                    step_count, malformed_count, max_steps, max_duration_sec,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    objective,
                    RunStatus.RUNNING.value,
                    provider,
                    model,
                    max_steps,
                    max_duration_sec,
                    now,
                    now,
                ),
            )
        return self.get_run(run_id)  # type: ignore[return-value]

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return self._row_to_run(row) if row else None

    def list_runs(self, limit: int = 20) -> list[RunRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_run(r) for r in rows]

    def update_run(
        self,
        run_id: str,
        *,
        status: RunStatus | None = None,
        step_count: int | None = None,
        malformed_count: int | None = None,
        final_answer: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        mark_completed: bool = False,
    ) -> RunRecord:
        now = utc_now_iso()
        fields: list[str] = ["updated_at = ?"]
        params: list[Any] = [now]

        if status is not None:
            fields.append("status = ?")
            params.append(status.value)
        if step_count is not None:
            fields.append("step_count = ?")
            params.append(step_count)
        if malformed_count is not None:
            fields.append("malformed_count = ?")
            params.append(malformed_count)
        if final_answer is not None:
            fields.append("final_answer = ?")
            params.append(redact_text(final_answer))
        if error_code is not None:
            fields.append("error_code = ?")
            params.append(error_code)
        if error_message is not None:
            fields.append("error_message = ?")
            params.append(redact_text(error_message))
        if mark_completed:
            fields.append("completed_at = ?")
            params.append(now)

        params.append(run_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE runs SET {', '.join(fields)} WHERE id = ?", params)
        run = self.get_run(run_id)
        if run is None:
            raise KeyError(f"Run {run_id} not found")
        return run

    # ------------------------------------------------------------------
    # Messages (Execution History)
    # ------------------------------------------------------------------

    def append_message(
        self,
        run_id: str,
        *,
        role: str,
        content: str | None = None,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        tool_args: dict[str, Any] | None = None,
    ) -> MessageRecord:
        now = utc_now_iso()
        safe_content = redact_text(content) if content is not None else None
        safe_args = redact_payload(tool_args) if tool_args is not None else None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq_no), 0) AS max_seq FROM messages WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            next_seq = int(row["max_seq"]) + 1
            conn.execute(
                """
                INSERT INTO messages (
                    run_id, seq_no, role, content, tool_name, tool_call_id, tool_args_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    next_seq,
                    role,
                    safe_content,
                    tool_name,
                    tool_call_id,
                    json.dumps(safe_args, sort_keys=True) if safe_args is not None else None,
                    now,
                ),
            )
        return MessageRecord(
            seq_no=next_seq,
            role=role,  # type: ignore[arg-type]
            content=safe_content,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            tool_args=safe_args,
            created_at=now,
        )

    def get_messages(self, run_id: str) -> list[MessageRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE run_id = ? ORDER BY seq_no ASC",
                (run_id,),
            ).fetchall()
        out: list[MessageRecord] = []
        for r in rows:
            out.append(
                MessageRecord(
                    seq_no=r["seq_no"],
                    role=r["role"],
                    content=r["content"],
                    tool_name=r["tool_name"],
                    tool_call_id=r["tool_call_id"],
                    tool_args=json.loads(r["tool_args_json"]) if r["tool_args_json"] else None,
                    created_at=r["created_at"],
                )
            )
        return out

    # ------------------------------------------------------------------
    # Approvals (Human-in-the-loop Gate + Idempotency)
    # ------------------------------------------------------------------

    def create_approval(
        self,
        *,
        run_id: str,
        tool_call_id: str,
        tool_name: str,
        args: dict[str, Any],
        idempotency_key: str,
    ) -> ApprovalRecord:
        approval_id = f"apr_{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO approvals (
                    id, run_id, tool_call_id, tool_name, args_json, idempotency_key, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    approval_id,
                    run_id,
                    tool_call_id,
                    tool_name,
                    json.dumps(args, sort_keys=True),
                    idempotency_key,
                    ApprovalStatus.PENDING.value,
                    now,
                ),
            )
        return self.get_approval(approval_id)  # type: ignore[return-value]

    def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        return self._row_to_approval(row) if row else None

    def get_pending_approval(self, run_id: str) -> ApprovalRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE run_id = ? AND status = 'PENDING' ORDER BY created_at DESC LIMIT 1",
                (run_id,),
            ).fetchone()
        return self._row_to_approval(row) if row else None

    def list_approvals(self, run_id: str) -> list[ApprovalRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM approvals WHERE run_id = ? ORDER BY created_at ASC",
                (run_id,),
            ).fetchall()
        return [self._row_to_approval(r) for r in rows]

    def resolve_approval_atomic(
        self,
        *,
        approval_id: str,
        decision: ApprovalStatus,
        decided_by: str,
        note: str | None = None,
    ) -> ApprovalRecord | None:
        """Atomically transition PENDING -> APPROVED/REJECTED; returns None if already resolved."""
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE approvals
                SET status = ?, decided_by = ?, decision_note = ?, decided_at = ?
                WHERE id = ? AND status = 'PENDING'
                """,
                (decision.value, decided_by, note, now, approval_id),
            )
            if cur.rowcount != 1:
                return None
        return self.get_approval(approval_id)

    # ------------------------------------------------------------------
    # Trace Events (Observability)
    # ------------------------------------------------------------------

    def append_trace(
        self,
        *,
        run_id: str,
        step_idx: int,
        event_type: EventType,
        tool_name: str | None = None,
        status: str | None = None,
        attempt: int = 1,
        latency_ms: float | None = None,
        payload: dict[str, Any] | None = None,
    ) -> TraceEventRecord:
        now = utc_now_iso()
        safe_payload = payload or {}
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq_no), 0) AS max_seq FROM trace_events WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            next_seq = int(row["max_seq"]) + 1
            conn.execute(
                """
                INSERT INTO trace_events (
                    run_id, seq_no, step_idx, event_type, tool_name, status, attempt, latency_ms, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    next_seq,
                    step_idx,
                    event_type.value,
                    tool_name,
                    status,
                    attempt,
                    round(latency_ms, 2) if latency_ms is not None else None,
                    json.dumps(safe_payload, sort_keys=True),
                    now,
                ),
            )

        record = TraceEventRecord(
            seq_no=next_seq,
            run_id=run_id,
            step_idx=step_idx,
            event_type=event_type,
            tool_name=tool_name,
            status=status,
            attempt=attempt,
            latency_ms=round(latency_ms, 2) if latency_ms is not None else None,
            payload=safe_payload,
            created_at=now,
        )

        if self.trace_log_path:
            with self._lock:
                self.trace_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.trace_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(record.model_dump_json() + "\n")

        return record

    def get_trace_events(self, run_id: str) -> list[TraceEventRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trace_events WHERE run_id = ? ORDER BY seq_no ASC",
                (run_id,),
            ).fetchall()
        return [
            TraceEventRecord(
                seq_no=r["seq_no"],
                run_id=r["run_id"],
                step_idx=r["step_idx"],
                event_type=EventType(r["event_type"]),
                tool_name=r["tool_name"],
                status=r["status"],
                attempt=r["attempt"],
                latency_ms=r["latency_ms"],
                payload=json.loads(r["payload_json"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Mock Incidents (Idempotent External System Backing Store)
    # ------------------------------------------------------------------

    def create_incident_idempotent(
        self,
        *,
        run_id: str,
        approval_id: str,
        title: str,
        description: str,
        severity: Severity,
    ) -> IncidentRecord:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM mock_incidents WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if existing:
                return self._row_to_incident(existing)

            count_row = conn.execute("SELECT COUNT(*) AS cnt FROM mock_incidents").fetchone()
            inc_id = f"INC-{int(count_row['cnt']) + 1:04d}"
            conn.execute(
                """
                INSERT INTO mock_incidents (id, run_id, approval_id, title, description, severity, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?)
                """,
                (inc_id, run_id, approval_id, title, description, severity.value, now),
            )
            row = conn.execute("SELECT * FROM mock_incidents WHERE id = ?", (inc_id,)).fetchone()
        return self._row_to_incident(row)

    def list_incidents(self, limit: int = 50) -> list[IncidentRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM mock_incidents ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_incident(r) for r in rows]

    # ------------------------------------------------------------------
    # Row Mappers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            id=row["id"],
            objective=row["objective"],
            status=RunStatus(row["status"]),
            provider=row["provider"],
            model=row["model"],
            step_count=row["step_count"],
            malformed_count=row["malformed_count"],
            max_steps=row["max_steps"],
            max_duration_sec=row["max_duration_sec"],
            final_answer=row["final_answer"],
            error_code=row["error_code"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
        )

    @staticmethod
    def _row_to_approval(row: sqlite3.Row) -> ApprovalRecord:
        return ApprovalRecord(
            id=row["id"],
            run_id=row["run_id"],
            tool_call_id=row["tool_call_id"],
            tool_name=row["tool_name"],
            args=json.loads(row["args_json"]),
            idempotency_key=row["idempotency_key"],
            status=ApprovalStatus(row["status"]),
            decided_by=row["decided_by"],
            decision_note=row["decision_note"],
            decided_at=row["decided_at"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_incident(row: sqlite3.Row) -> IncidentRecord:
        return IncidentRecord(
            id=row["id"],
            run_id=row["run_id"],
            approval_id=row["approval_id"],
            title=row["title"],
            description=row["description"],
            severity=Severity(row["severity"]),
            status=row["status"],
            created_at=row["created_at"],
        )
