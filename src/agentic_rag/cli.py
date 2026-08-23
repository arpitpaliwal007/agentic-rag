"""arag: command line entry point."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from agentic_rag.config import get_settings

app = typer.Typer(add_completion=False, help="Agentic RAG on open-source models.")
console = Console()


def _setup_logging(verbose: bool = False) -> None:
    settings = get_settings()
    logging.basicConfig(
        level=logging.DEBUG if verbose else getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@app.command()
def ingest(
    paths: list[Path] = typer.Argument(..., help="Files or directories to index."),
    force: bool = typer.Option(False, "--force", help="Re-index files even if unchanged."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Index documents (PDF, Markdown, TXT, HTML, DOCX, JSON)."""
    _setup_logging(verbose)
    from agentic_rag.ingest.pipeline import IngestionPipeline

    pipeline = IngestionPipeline()
    stats = pipeline.ingest_paths(paths, force=force)
    console.print(Panel.fit(json.dumps(stats.to_dict(), indent=2), title="ingestion"))
    console.print(pipeline.stats())


@app.command()
def seed(
    fetch: bool = typer.Option(False, "--fetch", help="Also pull Wikipedia extracts (needs network)."),
    force: bool = typer.Option(False, "--force"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Index the bundled demo corpus so the system works on a clean checkout."""
    _setup_logging(verbose)
    from agentic_rag.ingest.seed import seed as run_seed

    stats = run_seed(fetch=fetch, force=force)
    console.print(Panel.fit(json.dumps(stats.to_dict(), indent=2), title="seed"))


@app.command()
def ask(
    question: str = typer.Argument(...),
    show_steps: bool = typer.Option(True, "--steps/--no-steps"),
    show_sources: bool = typer.Option(True, "--sources/--no-sources"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Ask one question and print the answer with citations."""
    _setup_logging(verbose)
    from agentic_rag.agent.pipeline import AgenticRAG

    with console.status("thinking…"):
        result = AgenticRAG().answer(question)

    console.print(Panel(Markdown(result.answer or "(no answer)"), title="answer", border_style="cyan"))

    if show_steps and result.steps:
        table = Table("step", "node", "detail", title="graph trace", show_lines=False)
        for index, step in enumerate(result.steps, start=1):
            detail = {k: v for k, v in step.items() if k not in {"node", "at_ms"}}
            table.add_row(f"{index} ({step['at_ms']:.0f}ms)", step["node"], json.dumps(detail)[:110])
        console.print(table)

    if show_sources and result.citations:
        table = Table("marker", "source", "snippet", title="citations")
        for citation in result.citations:
            table.add_row(citation.marker, Path(citation.source).name, citation.snippet[:90] + "…")
        console.print(table)

    console.print(
        f"[dim]confidence={result.confidence}  tokens={sum(result.usage.values())}  "
        f"latency={result.latency_ms:.0f}ms  trace={result.trace_id}[/dim]"
    )


@app.command()
def chat(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Interactive multi-turn session in the terminal."""
    _setup_logging(verbose)
    from agentic_rag.agent.pipeline import AgenticRAG

    rag = AgenticRAG()
    history: list[dict[str, str]] = []
    console.print("[dim]Ctrl-C or 'exit' to quit.[/dim]")
    while True:
        try:
            question = console.input("[bold cyan]you >[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit", ""}:
            break
        result = rag.answer(question, history=history)
        console.print(Panel(Markdown(result.answer), border_style="cyan"))
        history.extend(
            [{"role": "user", "content": question}, {"role": "assistant", "content": result.answer}]
        )


@app.command("eval")
def run_eval(
    golden: Path | None = typer.Option(None, "--golden", help="Path to a golden set JSON."),
    write_default: bool = typer.Option(False, "--write-default", help="Write the bundled golden set and exit."),
    skip_judge: bool = typer.Option(False, "--skip-judge", help="Deterministic retrieval metrics only."),
    k: int = typer.Option(6, "--k"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Score the system against a golden set and write a JSON + HTML report."""
    _setup_logging(verbose)
    from agentic_rag.eval.dataset import DEFAULT_GOLDEN_SET, load_golden_set, write_golden_set
    from agentic_rag.eval.run import evaluate, save_report

    if write_default:
        path = write_golden_set(DEFAULT_GOLDEN_SET, golden)
        console.print(f"wrote {len(DEFAULT_GOLDEN_SET)} examples to {path}")
        raise typer.Exit()

    try:
        examples = load_golden_set(golden)
    except FileNotFoundError:
        console.print("[yellow]no golden set on disk, using the bundled one[/yellow]")
        examples = DEFAULT_GOLDEN_SET

    report = evaluate(examples, k=k, skip_judge=skip_judge)
    json_path, html_path = save_report(report)

    summary = report["summary"]
    table = Table("metric", "value", title="summary")
    for group in ("retrieval", "generation", "abstention"):
        for key, value in summary[group].items():
            table.add_row(f"{group}.{key}", f"{value:.3f}")
    table.add_row("latency.p50", f"{summary['latency_ms']['p50']:.0f} ms")
    table.add_row("avg_tokens", f"{summary['avg_tokens']:.0f}")
    console.print(table)
    console.print(f"[green]report:[/green] {html_path}\n[dim]{json_path}[/dim]")


@app.command()
def serve(
    host: str | None = typer.Option(None),
    port: int | None = typer.Option(None),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """Run the FastAPI service."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "agentic_rag.api.main:app",
        host=host or settings.api_host,
        port=port or settings.api_port,
        reload=reload,
    )


@app.command()
def ui(port: int = typer.Option(8501)) -> None:
    """Run the Streamlit chat UI."""
    import subprocess
    import sys

    app_path = Path(__file__).parent / "ui" / "app.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(port)],
        check=False,
    )


@app.command()
def stats() -> None:
    """Show what is currently indexed."""
    from agentic_rag.ingest.pipeline import IngestionPipeline

    console.print(json.dumps(IngestionPipeline().stats(), indent=2))


@app.command()
def graph() -> None:
    """Print the agent graph as Mermaid."""
    from agentic_rag.agent.pipeline import AgenticRAG

    console.print(AgenticRAG().mermaid())


@app.command()
def trace(trace_id: str | None = typer.Argument(None), limit: int = 20) -> None:
    """List recent traces, or print the spans of one."""
    from agentic_rag.obs.tracing import get_tracer

    tracer = get_tracer()
    if trace_id:
        for span in tracer.spans(trace_id):
            console.print(
                f"[cyan]{span['name']:<18}[/cyan] {span['duration_ms']:>8.1f}ms  "
                f"{json.dumps(span['attributes'])[:120]}"
            )
        return
    table = Table("trace id", "root", "spans", "duration", "status", "question", title="recent traces")
    for row in tracer.list_traces(limit):
        table.add_row(
            row["trace_id"][:12],
            row["root"],
            str(row["spans"]),
            f"{row['duration_ms']:.0f}ms",
            row["status"],
            str(row["question"])[:50],
        )
    console.print(table)


@app.command()
def reset(yes: bool = typer.Option(False, "--yes", "-y")) -> None:
    """Delete the index (vectors, BM25, manifest)."""
    if not yes and not typer.confirm("Delete the whole index?"):
        raise typer.Abort()
    from agentic_rag.ingest.pipeline import IngestionPipeline

    IngestionPipeline().reset()
    console.print("[yellow]index cleared[/yellow]")


if __name__ == "__main__":
    app()
