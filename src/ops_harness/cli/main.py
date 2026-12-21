from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

import typer
import uvicorn
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from ops_harness import __version__
from ops_harness.config import load_settings
from ops_harness.core import ApprovalConflictError, RunNotFoundError
from ops_harness.factory import HarnessRuntime, build_runtime, resolve_dataset_dir
from ops_harness.llm import create_llm_driver
from ops_harness.models import (
    ApprovalRecord,
    EventType,
    RunDetailResponse,
    RunStatus,
    TraceEventRecord,
)

app = typer.Typer(
    name="ops-harness",
    help="pi-inspired Operations Assistant Agent Harness (Interactive CLI + FastAPI Server).",
    no_args_is_help=False,
    invoke_without_command=True,
)
console = Console()

class CleanPrompt(Prompt):
    """Rich Prompt without the redundant trailing colon after `›`."""

    prompt_suffix = " "


_STATUS_STYLE: dict[str, str] = {
    "COMPLETED": "bold green",
    "WAITING_APPROVAL": "bold yellow",
    "RUNNING": "bold cyan",
    "REJECTED": "bold magenta",
    "FAILED_MAX_STEPS": "bold red",
    "TIMED_OUT": "bold red",
    "FAILED_LOOP_DETECTED": "bold red",
    "FAILED_MALFORMED": "bold red",
    "FAILED_ERROR": "bold red",
}

_SEV_STYLE: dict[str, str] = {
    "P1": "bold white on red",
    "P2": "bold black on yellow",
    "P3": "bold white on blue",
    "P4": "bold white on grey37",
}


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def render_banner(rt: HarnessRuntime, out: Console | None = None) -> None:
    c = out or console
    cfg = rt.settings
    header = Text()
    header.append("π ", style="bold cyan")
    header.append("ops-harness", style="bold white")
    header.append(f"  v{__version__}", style="dim")
    header.append("  ·  Operations Assistant Agent Harness\n", style="dim white")
    header.append("model ", style="dim")
    header.append(f"{rt.llm.provider_name}/{rt.llm.model_name}", style="cyan")
    header.append("   rag ", style="dim")
    rag_mode = "hybrid-rrf" if cfg.embedding_api_key else "local-bm25"
    header.append(f"{rag_mode} ({len(rt.retriever.chunks)} chunks)", style="green")
    header.append("   guards ", style="dim")
    header.append(f"steps≤{cfg.default_max_steps} · time≤{cfg.default_max_duration_sec:.0f}s · approval=ON\n", style="yellow")
    header.append("db ", style="dim")
    header.append(str(cfg.database_path), style="dim white")
    header.append("   commands ", style="dim")
    header.append("/scenarios  /kb  /services  /runs  /approve  /reject  /trace  /incidents  /help  /quit", style="bright_black")

    c.print(
        Panel(
            header,
            border_style="cyan",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )


def render_live_event(ev: TraceEventRecord, out: Console | None = None) -> None:
    """Render a single pi-style event row in real time during agent execution."""
    c = out or console
    step_tag = f"[dim]step {ev.step_idx}[/dim]"
    lat = f" [dim]({ev.latency_ms:.1f}ms)[/dim]" if ev.latency_ms is not None else ""

    if ev.event_type == EventType.RUN_STARTED:
        c.print(Rule(f"[bold cyan]Run {ev.run_id}[/bold cyan]", style="cyan"))
        return

    if ev.event_type == EventType.LLM_REQUEST:
        return  # Keep terminal crisp; show response/tool proposal instead

    if ev.event_type == EventType.LLM_MALFORMED:
        c.print(
            f"  {step_tag}  [bold red]⚠ malformed[/bold red]  attempt={ev.attempt}  "
            f"[red]{ev.payload.get('error', '')}[/red]{lat}"
        )
        return

    if ev.event_type == EventType.TOOL_CALL_PROPOSED:
        thought = ev.payload.get("thought")
        if thought:
            c.print(f"  {step_tag}  [dim italic]💭 {thought}[/dim italic]")
        args_str = _truncate(json.dumps(ev.payload.get("arguments", {}), ensure_ascii=False), 120)
        c.print(
            f"  {step_tag}  [bold cyan]⚙ tool[/bold cyan]       [bold white]{ev.tool_name}[/bold white]"
            f"[dim]({args_str})[/dim]{lat}"
        )
        return

    if ev.event_type == EventType.TOOL_RETRY:
        c.print(
            f"  {step_tag}  [bold yellow]↻ retry[/bold yellow]      {ev.tool_name} "
            f"[yellow]attempt #{ev.attempt} failed ({ev.payload.get('error', '')}) "
            f"→ backoff {ev.payload.get('backoff_sec')}s[/yellow]"
        )
        return

    if ev.event_type == EventType.TOOL_VALIDATION_FAILED:
        c.print(
            f"  {step_tag}  [bold red]✗ invalid[/bold red]    {ev.tool_name} "
            f"[red]{ev.payload.get('error') or ev.payload.get('error_message', '')}[/red]"
        )
        return

    if ev.event_type == EventType.TOOL_EXECUTED:
        out_data = ev.payload.get("output") or {}
        summary = _summarize_tool_output(ev.tool_name or "", out_data)
        attempt_badge = f" [yellow](recovered attempt {ev.attempt})[/yellow]" if ev.attempt > 1 else ""
        c.print(f"  {step_tag}  [bold green]✓ ok[/bold green]         {summary}{attempt_badge}{lat}")
        return

    if ev.event_type in {EventType.TOOL_FAILED, EventType.TOOL_OUTPUT_INVALID}:
        c.print(
            f"  {step_tag}  [bold red]✗ failed[/bold red]     {ev.tool_name} "
            f"[red]{ev.payload.get('error_code')}: {ev.payload.get('error_message')}[/red]{lat}"
        )
        return

    if ev.event_type == EventType.APPROVAL_REQUESTED:
        c.print(
            f"  {step_tag}  [bold yellow]🛡 gate[/bold yellow]       "
            f"[yellow]Paused before `{ev.tool_name}` — operator approval required[/yellow]"
        )
        return

    if ev.event_type == EventType.APPROVAL_RESOLVED:
        color = "green" if ev.status == "APPROVED" else "magenta"
        c.print(
            f"  {step_tag}  [bold {color}]🛡 decision[/bold {color}]   "
            f"[{color}]{ev.status}[/{color}] by {ev.payload.get('decided_by')}"
        )
        return

    if ev.event_type == EventType.LIMIT_REACHED:
        c.print(
            f"  {step_tag}  [bold red]⛔ guard[/bold red]      "
            f"[red]Limit reached: {ev.payload.get('limit')} ({ev.status})[/red]"
        )


def _summarize_tool_output(tool_name: str, out: dict[str, Any]) -> str:
    if tool_name == "get_service_status":
        st = str(out.get("status", "unknown")).upper()
        st_color = {"HEALTHY": "green", "DEGRADED": "yellow", "DOWN": "bold red"}.get(st, "white")
        return (
            f"[bold]{out.get('service_name')}[/bold] [{st_color}]{st}[/{st_color}] "
            f"[dim]p99={out.get('latency_p99_ms')}ms · err={out.get('error_rate_pct')}% · "
            f"alerts={len(out.get('active_alerts') or [])}[/dim]"
        )
    if tool_name == "search_knowledge_base":
        hits = out.get("results") or []
        mode = out.get("retrieval_mode", "bm25")
        if not hits:
            return f"[dim]KB ({mode}): 0 hits[/dim]"
        top = ", ".join(f"{h['doc_id']}({h['section']}: {h['score']})" for h in hits[:3])
        return f"KB ({mode}) {len(hits)} hits → [cyan]{top}[/cyan]"
    if tool_name == "create_incident":
        sev = str(out.get("severity", "P3"))
        style = _SEV_STYLE.get(sev, "bold")
        return f"Incident [bold green]{out.get('incident_id')}[/bold green] [{style}] {sev} [/{style}] — {out.get('title')}"
    return _truncate(json.dumps(out), 100)


def render_approval_card(approval: ApprovalRecord, out: Console | None = None) -> None:
    c = out or console
    args = approval.args
    sev = str(args.get("severity", "P3"))
    sev_style = _SEV_STYLE.get(sev, "bold yellow")

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold dim", width=16)
    grid.add_column()
    grid.add_row("Approval ID", f"[cyan]{approval.id}[/cyan]")
    grid.add_row("Tool", f"[bold white]{approval.tool_name}[/bold white]  [dim](requires_approval=True)[/dim]")
    grid.add_row("Severity", f"[{sev_style}] {sev} [/{sev_style}]")
    grid.add_row("Title", f"[bold]{args.get('title', '')}[/bold]")
    grid.add_row("Description", str(args.get("description", "")))
    grid.add_row("Idempotency Key", f"[dim]{approval.idempotency_key}[/dim]")

    c.print()
    c.print(
        Panel(
            grid,
            title="[bold yellow]🛡  HUMAN APPROVAL REQUIRED[/bold yellow]",
            subtitle="[dim]Arguments are locked in SQLite — LLM cannot mutate after review[/dim]",
            border_style="yellow",
            box=box.HEAVY,
            padding=(1, 2),
        )
    )


def render_run_summary(detail: RunDetailResponse, out: Console | None = None) -> None:
    c = out or console
    run = detail.run
    st_style = _STATUS_STYLE.get(run.status.value, "bold white")

    if run.final_answer:
        body: Any = Markdown(run.final_answer)
        border = "green" if run.status == RunStatus.COMPLETED else "magenta"
    elif run.error_message:
        body = Text(f"{run.error_code or 'ERROR'}: {run.error_message}", style="red")
        border = "red"
    else:
        body = Text(
            f"Run paused in status {run.status.value}. Use `/approve {run.id}` or `/reject {run.id}` to decide.",
            style="yellow",
        )
        border = "yellow"

    c.print()
    c.print(
        Panel(
            body,
            title=f"[{st_style}]{run.status.value}[/{st_style}]  [dim]· {run.id}[/dim]",
            subtitle=f"[dim]steps={run.step_count}/{run.max_steps} · provider={run.provider}/{run.model}[/dim]",
            border_style=border,
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )


def render_trace_tree(rt: HarnessRuntime, run_id: str, out: Console | None = None) -> None:
    c = out or console
    trace = rt.harness.get_run_trace(run_id)
    st_style = _STATUS_STYLE.get(trace.status.value, "white")
    root = Tree(
        f"[bold cyan]{trace.run_id}[/bold cyan]  [{st_style}]{trace.status.value}[/{st_style}]  "
        f"[dim]steps={trace.step_count} · events={trace.total_events} · latency={trace.total_latency_ms:.1f}ms[/dim]"
    )
    for ev in trace.events:
        lat = f" [dim]{ev.latency_ms:.1f}ms[/dim]" if ev.latency_ms is not None else ""
        tool = f" [cyan]{ev.tool_name}[/cyan]" if ev.tool_name else ""
        branch = root.add(
            f"[dim]#{ev.seq_no:02d} step={ev.step_idx}[/dim]  [bold]{ev.event_type.value}[/bold]{tool}  "
            f"[dim]{ev.status or ''}[/dim]{lat}"
        )
        if ev.payload:
            compact = _truncate(json.dumps(ev.payload, ensure_ascii=False), 150)
            branch.add(f"[bright_black]{compact}[/bright_black]")
    c.print(Panel(root, title="[bold cyan]Execution Trace[/bold cyan]", border_style="cyan", box=box.ROUNDED))


def _load_scenarios(rt: HarnessRuntime) -> list[dict[str, Any]]:
    path = resolve_dataset_dir(rt.settings) / "eval_scenarios.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_scenario_assertions(
    sc: dict[str, Any],
    detail: RunDetailResponse,
    trace_events: list[TraceEventRecord],
) -> tuple[bool, list[str]]:
    """Verify every declared expectation in `eval_scenarios.jsonl`."""
    failures: list[str] = []

    if detail.run.status.value != sc["expected_final_status"]:
        failures.append(f"status={detail.run.status.value} != {sc['expected_final_status']}")

    if "expects_approval" in sc:
        had_approval = len(detail.approvals) > 0
        if had_approval != bool(sc["expects_approval"]):
            failures.append(f"approval={had_approval} != {sc['expects_approval']}")

    if "expected_severity" in sc:
        actual_sev = detail.approvals[0].args.get("severity") if detail.approvals else None
        if actual_sev != sc["expected_severity"]:
            failures.append(f"severity={actual_sev} != {sc['expected_severity']}")

    if "expected_tools" in sc:
        expected_tools = list(sc["expected_tools"])
        # For rejected scenarios, verify only executed tools (create_incident must NOT execute).
        if sc.get("approval_decision") == "reject":
            actual_tools = [e.tool_name for e in trace_events if e.event_type == EventType.TOOL_EXECUTED and e.tool_name]
        else:
            actual_tools = [
                e.tool_name
                for e in trace_events
                if e.event_type in {EventType.TOOL_CALL_PROPOSED, EventType.TOOL_EXECUTED} and e.tool_name
            ]
        actual_unique = list(dict.fromkeys(actual_tools))
        if expected_tools == []:
            if actual_unique:
                failures.append(f"expected no tools, got {actual_unique}")
        else:
            missing = [t for t in expected_tools if t not in actual_unique]
            if missing:
                failures.append(f"missing tools {missing} (got {actual_unique})")
            if sc.get("approval_decision") == "reject" and "create_incident" in actual_unique:
                failures.append("create_incident unexpectedly executed on reject")

    return len(failures) == 0, failures


async def execute_interactive_run(
    rt: HarnessRuntime,
    objective: str,
    *,
    max_steps: int | None = None,
    max_duration_sec: float | None = None,
    auto_decision: str | None = None,
    out: Console | None = None,
) -> RunDetailResponse:
    c = out or console
    detail = await rt.harness.start_run(
        objective,
        max_steps=max_steps,
        max_duration_sec=max_duration_sec,
        on_event=lambda ev: render_live_event(ev, out=c),
    )

    if detail.run.status == RunStatus.WAITING_APPROVAL and detail.pending_approval:
        render_approval_card(detail.pending_approval, out=c)
        if auto_decision == "approve":
            choice = "a"
        elif auto_decision == "reject":
            choice = "r"
        else:
            choice = CleanPrompt.ask(
                "  [bold yellow]Decision[/bold yellow] ([green]a[/green]=Approve, [red]r[/red]=Reject, [dim]s[/dim]=Leave pending)",
                choices=["a", "r", "s"],
                default="a",
                console=c,
            )

        if choice == "a":
            detail = await rt.harness.approve_run(
                detail.run.id,
                approval_id=detail.pending_approval.id,
                decided_by="cli-operator",
                note="Approved via interactive CLI",
                on_event=lambda ev: render_live_event(ev, out=c),
            )
        elif choice == "r":
            note = (
                "Rejected via CLI"
                if auto_decision
                else CleanPrompt.ask(
                    "  [dim]Rejection reason[/dim]",
                    default="Not warranted at this time",
                    console=c,
                )
            )
            detail = await rt.harness.reject_run(
                detail.run.id,
                approval_id=detail.pending_approval.id,
                decided_by="cli-operator",
                note=note,
                on_event=lambda ev: render_live_event(ev, out=c),
            )
        else:
            c.print(f"  [dim]Run {detail.run.id} remains WAITING_APPROVAL in SQLite.[/dim]")

    render_run_summary(detail, out=c)
    return detail


def _resolve_pending_from_cli(
    rt: HarnessRuntime,
    *,
    run_id: str,
    approve_flag: bool,
    note: str | None = None,
    decided_by: str = "cli-operator",
    out: Console | None = None,
) -> RunDetailResponse:
    c = out or console
    detail = rt.harness.get_run_detail(run_id)
    if detail.pending_approval:
        render_approval_card(detail.pending_approval, out=c)
    if approve_flag:
        result = asyncio.run(
            rt.harness.approve_run(
                run_id,
                decided_by=decided_by,
                note=note or "Approved via CLI",
                on_event=lambda ev: render_live_event(ev, out=c),
            )
        )
    else:
        result = asyncio.run(
            rt.harness.reject_run(
                run_id,
                decided_by=decided_by,
                note=note or "Rejected via CLI",
                on_event=lambda ev: render_live_event(ev, out=c),
            )
        )
    render_run_summary(result, out=c)
    return result


def _handle_slash_command(cmd: str, rt: HarnessRuntime, last_run_id: str | None) -> tuple[bool, str | None]:
    parts = cmd.strip().split(maxsplit=1)
    name = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if name in {"/quit", "/exit", "/q"}:
        console.print("[dim]Bye![/dim]")
        return False, last_run_id

    if name == "/help":
        tbl = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan")
        tbl.add_column("Command", style="cyan")
        tbl.add_column("Description")
        tbl.add_row("<any objective>", "Run the agent harness on your operations request")
        tbl.add_row("/scenarios", "List built-in evaluation & demo scenarios from dataset/")
        tbl.add_row("/demo <1-10>", "Run scenario #N from eval_scenarios.jsonl")
        tbl.add_row("/kb [query]", "List all indexed SRE runbooks or run a quick BM25 search")
        tbl.add_row("/services", "Inspect mock service catalog and fault injection modes")
        tbl.add_row("/tools", "Show registered tools, Pydantic schemas & approval policies")
        tbl.add_row("/runs", "List recent runs stored in SQLite")
        tbl.add_row("/approve [run_id] [note]", "Approve a pending WAITING_APPROVAL run (defaults to last run)")
        tbl.add_row("/reject [run_id] [reason]", "Reject a pending WAITING_APPROVAL run (defaults to last run)")
        tbl.add_row("/trace [run_id]", "Inspect structured execution trace tree (defaults to last run)")
        tbl.add_row("/incidents", "List human-approved incidents created in mock_incidents")
        tbl.add_row("/quit", "Exit interactive session")
        console.print(Panel(tbl, title="[bold cyan]Commands[/bold cyan]", border_style="cyan", box=box.ROUNDED))
        return True, last_run_id

    if name == "/scenarios":
        scenarios = _load_scenarios(rt)
        tbl = Table(box=box.ROUNDED, border_style="cyan", title="Evaluation & Demo Scenarios")
        tbl.add_column("#", style="dim", width=3)
        tbl.add_column("ID", style="cyan")
        tbl.add_column("Scenario", style="bold")
        tbl.add_column("Expected")
        for idx, sc in enumerate(scenarios, start=1):
            tbl.add_row(str(idx), sc["scenario_id"], sc["name"], sc["expected_final_status"])
        console.print(tbl)
        console.print("[dim]Tip: run `/demo 2` to try the payment-api P1 outage approval gate![/dim]")
        return True, last_run_id

    if name == "/demo":
        scenarios = _load_scenarios(rt)
        try:
            num = int(arg or "2")
            if num < 1 or num > len(scenarios):
                raise IndexError("out of range")
            sc = scenarios[num - 1]
        except (ValueError, IndexError):
            console.print(f"[red]Usage: /demo <1-{len(scenarios)}>[/red]")
            return True, last_run_id
        console.print(f"[dim]Running {sc['scenario_id']}: {sc['objective']}[/dim]")
        detail = asyncio.run(execute_interactive_run(rt, sc["objective"]))
        return True, detail.run.id

    if name == "/kb":
        if not arg:
            docs = rt.retriever.list_documents()
            tbl = Table(box=box.ROUNDED, border_style="cyan", title=f"Knowledge Base Catalog ({len(docs)} documents)")
            tbl.add_column("Doc ID", style="cyan")
            tbl.add_column("Category", style="dim")
            tbl.add_column("Service", style="green")
            tbl.add_column("Title", style="bold")
            for d in docs:
                tbl.add_row(d["doc_id"], d["category"], d["service"], d["title"])
            console.print(tbl)
            console.print("[dim]Tip: run `/kb payment-api 503` to search runbook chunks directly.[/dim]")
        else:
            mode, hits = asyncio.run(rt.retriever.search(arg, top_k=5))
            if not hits:
                console.print(f"[yellow]No knowledge base hits for '{arg}' (mode={mode}).[/yellow]")
            else:
                tbl = Table(box=box.ROUNDED, border_style="cyan", title=f"KB Search ({mode}): {arg}")
                tbl.add_column("Doc", style="cyan")
                tbl.add_column("Section", style="dim")
                tbl.add_column("Score", justify="right")
                tbl.add_column("Snippet")
                for h in hits:
                    tbl.add_row(h.doc_id, h.section, f"{h.score:.2f}", _truncate(h.snippet.replace("\n", " "), 90))
                console.print(tbl)
        return True, last_run_id

    if name in {"/approve", "/reject"}:
        tokens = arg.split(maxsplit=1) if arg else []
        target = tokens[0] if tokens and tokens[0].startswith("run_") else last_run_id
        note = tokens[1] if (tokens and tokens[0].startswith("run_") and len(tokens) > 1) else (arg if tokens and not tokens[0].startswith("run_") else None)
        if not target:
            console.print(f"[yellow]No pending run selected. Usage: {name} <run_id> [note][/yellow]")
            return True, last_run_id
        try:
            _resolve_pending_from_cli(rt, run_id=target, approve_flag=(name == "/approve"), note=note)
        except (RunNotFoundError, ApprovalConflictError) as exc:
            console.print(f"[red]{exc}[/red]")
        return True, target

    if name == "/services":
        ds = resolve_dataset_dir(rt.settings) / "services.jsonl"
        tbl = Table(box=box.ROUNDED, border_style="cyan", title="Mock Service Catalog")
        tbl.add_column("Service", style="bold")
        tbl.add_column("Tier", style="dim")
        tbl.add_column("Status")
        tbl.add_column("p99", justify="right")
        tbl.add_column("Err%", justify="right")
        tbl.add_column("Fault Mode", style="yellow")
        for line in ds.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            s = json.loads(line)
            st = s["status"].upper()
            st_col = {"HEALTHY": "green", "DEGRADED": "yellow", "DOWN": "bold red"}.get(st, "white")
            tbl.add_row(
                s["service_name"],
                s["tier"],
                f"[{st_col}]{st}[/{st_col}]",
                f"{s['latency_p99_ms']}ms",
                f"{s['error_rate_pct']}%",
                s.get("fault_mode", "none"),
            )
        console.print(tbl)
        return True, last_run_id

    if name == "/tools":
        tbl = Table(box=box.ROUNDED, border_style="cyan", title="Registered Harness Tools")
        tbl.add_column("Tool", style="bold cyan")
        tbl.add_column("Approval", justify="center")
        tbl.add_column("Retryable", justify="center")
        tbl.add_column("Description")
        for spec in rt.registry.list_specs():
            apr = "[bold yellow]REQUIRED[/bold yellow]" if spec.requires_approval else "[green]auto[/green]"
            ret = "[green]yes[/green]" if spec.retryable else "[dim]no[/dim]"
            tbl.add_row(spec.name, apr, ret, spec.description)
        console.print(tbl)
        return True, last_run_id

    if name == "/runs":
        runs = rt.repo.list_runs(limit=15)
        tbl = Table(box=box.ROUNDED, border_style="cyan", title="Recent Runs (SQLite)")
        tbl.add_column("Run ID", style="cyan")
        tbl.add_column("Status")
        tbl.add_column("Steps", justify="right")
        tbl.add_column("Objective")
        for r in runs:
            st_style = _STATUS_STYLE.get(r.status.value, "white")
            tbl.add_row(
                r.id,
                f"[{st_style}]{r.status.value}[/{st_style}]",
                f"{r.step_count}/{r.max_steps}",
                _truncate(r.objective, 65),
            )
        console.print(tbl)
        return True, last_run_id

    if name == "/trace":
        target = arg or last_run_id
        if not target:
            console.print("[yellow]No run yet. Provide a run_id or execute an objective first.[/yellow]")
            return True, last_run_id
        try:
            render_trace_tree(rt, target)
        except RunNotFoundError as exc:
            console.print(f"[red]{exc}[/red]")
        return True, last_run_id

    if name == "/incidents":
        incs = rt.repo.list_incidents(limit=20)
        if not incs:
            console.print("[dim]No incidents created yet.[/dim]")
            return True, last_run_id
        tbl = Table(box=box.ROUNDED, border_style="red", title="Created Mock Incidents")
        tbl.add_column("ID", style="bold green")
        tbl.add_column("Sev", justify="center")
        tbl.add_column("Run ID", style="cyan")
        tbl.add_column("Title")
        for inc in incs:
            sev_style = _SEV_STYLE.get(inc.severity.value, "white")
            tbl.add_row(inc.id, f"[{sev_style}] {inc.severity.value} [/{sev_style}]", inc.run_id, inc.title)
        console.print(tbl)
        return True, last_run_id

    console.print(f"[yellow]Unknown command '{name}'. Type /help for available commands.[/yellow]")
    return True, last_run_id


@app.callback()
def default_entry(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        chat()


@app.command()
def chat() -> None:
    """Launch the pi-inspired interactive Ops Agent Harness terminal session."""
    rt = build_runtime()
    render_banner(rt)
    last_run_id: str | None = None

    while True:
        try:
            console.print()
            raw = CleanPrompt.ask("[bold cyan]π ops[/bold cyan] [dim]›[/dim]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session closed.[/dim]")
            break

        if not raw:
            continue
        if raw.startswith("/"):
            keep_going, last_run_id = _handle_slash_command(raw, rt, last_run_id)
            if not keep_going:
                break
            continue

        detail = asyncio.run(execute_interactive_run(rt, raw))
        last_run_id = detail.run.id


@app.command()
def run(
    objective: str = typer.Argument(..., help="Operations objective for the agent."),
    max_steps: int | None = typer.Option(None, "--max-steps", help="Override step limit."),
    max_duration: float | None = typer.Option(None, "--max-duration", help="Override wall-clock limit (seconds)."),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Automatically approve incident creation (demo/CI)."),
    auto_reject: bool = typer.Option(False, "--auto-reject", help="Automatically reject incident creation (demo/CI)."),
    show_trace: bool = typer.Option(False, "--trace", help="Display full trace tree after completion."),
) -> None:
    """Execute a single objective through the Agent Harness from the command line."""
    if auto_approve and auto_reject:
        console.print("[bold red]Error:[/bold red] --auto-approve and --auto-reject are mutually exclusive.")
        raise typer.Exit(code=2)

    rt = build_runtime()
    render_banner(rt)
    decision = "approve" if auto_approve else ("reject" if auto_reject else None)
    detail = asyncio.run(
        execute_interactive_run(
            rt,
            objective,
            max_steps=max_steps,
            max_duration_sec=max_duration,
            auto_decision=decision,
        )
    )
    if show_trace:
        render_trace_tree(rt, detail.run.id)


@app.command()
def approve(
    run_id: str = typer.Argument(..., help="Run ID currently in WAITING_APPROVAL."),
    note: str | None = typer.Option(None, "--note", help="Optional approval audit note."),
    decided_by: str = typer.Option("cli-operator", "--by", help="Operator identity."),
) -> None:
    """Approve a pending WAITING_APPROVAL run and resume execution."""
    rt = build_runtime()
    try:
        _resolve_pending_from_cli(rt, run_id=run_id, approve_flag=True, note=note, decided_by=decided_by)
    except (RunNotFoundError, ApprovalConflictError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


@app.command()
def reject(
    run_id: str = typer.Argument(..., help="Run ID currently in WAITING_APPROVAL."),
    note: str | None = typer.Option(None, "--note", help="Reason for rejecting incident creation."),
    decided_by: str = typer.Option("cli-operator", "--by", help="Operator identity."),
) -> None:
    """Reject a pending WAITING_APPROVAL run without executing create_incident."""
    rt = build_runtime()
    try:
        _resolve_pending_from_cli(rt, run_id=run_id, approve_flag=False, note=note, decided_by=decided_by)
    except (RunNotFoundError, ApprovalConflictError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


@app.command()
def trace(run_id: str = typer.Argument(..., help="Run ID to inspect.")) -> None:
    """Render the persisted structured execution trace for a run."""
    rt = build_runtime()
    try:
        render_trace_tree(rt, run_id)
    except RunNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


@app.command()
def serve(
    host: str | None = typer.Option(None, help="Bind host (defaults to API_HOST from .env)."),
    port: int | None = typer.Option(None, help="Bind port (defaults to API_PORT from .env)."),
    reload: bool = typer.Option(False, help="Enable hot reload."),
) -> None:
    """Start the FastAPI REST API server (compatible with docs/postman_collection.json)."""
    cfg = load_settings()
    bind_host = host or cfg.api_host
    bind_port = port if port is not None else cfg.api_port
    driver = create_llm_driver(cfg)
    console.print(
        Panel(
            f"[bold cyan]Ops Agent Harness API[/bold cyan] starting on [green]http://{bind_host}:{bind_port}[/green]\n"
            f"[dim]Swagger UI: http://{bind_host}:{bind_port}/docs  ·  Provider: {driver.provider_name}/{driver.model_name}[/dim]",
            border_style="cyan",
            box=box.ROUNDED,
        )
    )
    uvicorn.run("ops_harness.api.app:create_app", factory=True, host=bind_host, port=bind_port, reload=reload)


@app.command("eval")
def run_eval() -> None:
    """Run all offline evaluation scenarios in an isolated temporary DB and print a full scorecard."""
    with tempfile.TemporaryDirectory(prefix="ops_harness_eval_") as tmpdir:
        cfg = load_settings()
        cfg.llm_provider = "mock"
        cfg.database_path = Path(tmpdir) / "eval.db"
        cfg.trace_log_path = Path(tmpdir) / "eval_traces.jsonl"
        cfg.tool_timeout_sec = 0.25
        cfg.tool_retry_base_delay_sec = 0.02
        rt = build_runtime(settings=cfg, service_timeout_sleep_sec=1.0)
        scenarios = _load_scenarios(rt)

        tbl = Table(box=box.ROUNDED, border_style="cyan", title="Offline Harness Evaluation Scorecard (Isolated DB)")
        tbl.add_column("ID", style="cyan")
        tbl.add_column("Scenario", style="bold")
        tbl.add_column("Status")
        tbl.add_column("Checks")
        tbl.add_column("Steps", justify="right")
        tbl.add_column("Result", justify="center")

        passed = 0
        for sc in scenarios:
            detail = asyncio.run(rt.harness.start_run(sc["objective"], max_steps=5))
            if sc.get("approval_decision") == "reject" and detail.run.status == RunStatus.WAITING_APPROVAL:
                detail = asyncio.run(
                    rt.harness.reject_run(detail.run.id, decided_by="eval-runner", note="Scenario reject test")
                )
            trace_res = rt.harness.get_run_trace(detail.run.id)
            ok, failures = evaluate_scenario_assertions(sc, detail, trace_res.events)
            if ok:
                passed += 1
            checks_txt = "[green]status · approval · sev · tools[/green]" if ok else f"[red]{'; '.join(failures)}[/red]"
            tbl.add_row(
                sc["scenario_id"],
                sc["name"],
                detail.run.status.value,
                checks_txt,
                str(detail.run.step_count),
                "[bold green]PASS[/bold green]" if ok else "[bold red]FAIL[/bold red]",
            )

        console.print(tbl)
        console.print(f"\n[bold]Score:[/bold] {passed}/{len(scenarios)} passed [dim](real DB & logs untouched)[/dim]")
        if passed != len(scenarios):
            raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
