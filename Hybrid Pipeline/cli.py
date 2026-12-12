"""
Hybrid Pipeline CLI
====================

Commands:
    index   Parse a repository, build AST JSON, and index into ChromaDB.
    ask     Ask a question using the full Hybrid RAG pipeline.

Examples:
    python cli.py index repositories/flask
    python cli.py index repositories/flask --output results/flask_ast.json --force

    python cli.py ask results/flask_ast.json "What breaks if I change dispatch_request?"
    python cli.py ask results/flask_ast.json "How does authentication work?" --top-k 8 --depth 3
"""

import argparse
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent

# Ensure hybrid_pipeline is importable regardless of invocation directory.
import sys as _sys
if str(PACKAGE_DIR) not in _sys.path:
    _sys.path.insert(0, str(PACKAGE_DIR))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hybrid RAG Pipeline — graph + semantic fusion for codebase Q&A."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- index ---
    idx = sub.add_parser("index", help="Parse a repo and build its AST + vector index.")
    idx.add_argument("repository", type=Path, help="Path to the repository to index.")
    idx.add_argument(
        "--output", type=Path, default=None,
        help="AST JSON output path (default: results/<repo_name>_ast.json).",
    )
    idx.add_argument(
        "--force", action="store_true",
        help="Re-index even if the vector collection already has data.",
    )

    # --- ask ---
    ask = sub.add_parser("ask", help="Ask a question using Hybrid RAG.")
    ask.add_argument("ast_json", type=Path, help="Path to the AST JSON file.")
    ask.add_argument("query", nargs="+", help="Your question.")
    ask.add_argument("--model", default="gpt-4o-mini", help="OpenAI model for generation.")
    ask.add_argument("--top-k", type=int, default=5, dest="top_k", help="Semantic results to fetch.")
    ask.add_argument("--depth", type=int, default=5, help="Max graph traversal depth.")

    return parser


def cmd_index(args) -> int:
    from hybrid_pipeline import HybridRAGPipeline
    from rich.console import Console

    console = Console()

    repo = args.repository.expanduser()
    if not repo.is_absolute():
        repo = (PACKAGE_DIR / repo).resolve()

    if not repo.is_dir():
        console.print(f"[red]Repository not found: {repo}[/]")
        return 1

    # Determine AST output path
    if args.output:
        ast_json = Path(args.output).expanduser()
    else:
        out_dir = PACKAGE_DIR / "results"
        out_dir.mkdir(exist_ok=True)
        ast_json = out_dir / f"{repo.name}_ast.json"

    console.print(f"[bold cyan]Indexing repository:[/] {repo}")
    console.print(f"[bold cyan]AST output:[/] {ast_json}")

    try:
        pipeline = HybridRAGPipeline(ast_json_path=str(ast_json))
        with console.status("[bold green]Parsing and indexing ..."):
            count = pipeline.index_repository(str(repo), force=args.force)
        console.print(f"\n[bold green]✓ Done![/] [cyan]{count}[/] chunks indexed.")
        console.print(f"\nNext:\n  python cli.py ask {ast_json} \"Your question here\"")
        return 0
    except Exception as e:
        console.print(f"[red]Error: {e}[/]")
        return 1


def cmd_ask(args) -> int:
    from hybrid_pipeline import HybridRAGPipeline
    from rich import box
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.table import Table

    console = Console()

    ast_json = args.ast_json.expanduser()
    if not ast_json.is_absolute():
        ast_json = (PACKAGE_DIR / ast_json).resolve()

    if not ast_json.exists():
        console.print(f"[red]AST JSON not found: {ast_json}[/]")
        console.print("Run:  python cli.py index <repo_path>  first.")
        return 1

    query = " ".join(args.query)

    try:
        pipeline = HybridRAGPipeline(ast_json_path=str(ast_json), model=args.model)
        answer, matches, graph_ctx, pipeline_data = pipeline.answer_query(
            query, n_results=args.top_k, depth=args.depth
        )

        # Answer panel
        console.print()
        console.print(Panel(query, title="Question", border_style="cyan", padding=(0, 1)))
        console.print(Panel(Markdown(answer), title="[bold]Hybrid RAG Answer[/]", border_style="green", padding=(1, 2)))

        # Semantic sources table
        if matches:
            tbl = Table(
                title=f"Semantic Sources ({len(matches)})",
                box=box.SIMPLE_HEAVY, show_lines=True,
            )
            tbl.add_column("#", style="dim", width=3, justify="right")
            tbl.add_column("File", style="cyan")
            tbl.add_column("Lines", style="yellow", justify="right")
            tbl.add_column("Distance", style="dim", justify="right")
            for i, m in enumerate(matches, 1):
                meta = m["metadata"]
                dist = m.get("distance")
                tbl.add_row(
                    str(i),
                    meta["file"],
                    f"{meta.get('line', '?')}-{meta.get('end_line', '?')}",
                    f"{dist:.3f}" if dist is not None else "n/a",
                )
            console.print(tbl)
        else:
            console.print("[dim]No semantic chunks matched.[/]")

        # Graph context indicator
        if "No structural graph data" not in graph_ctx:
            console.print("[bold yellow]\nGraph context used:[/]")
            console.print(f"[dim]{graph_ctx}[/]")
            console.print("[green]✓ Structural call paths included in context[/]")
        else:
            console.print("[yellow]⚠ No graph nodes matched — answer is purely semantic.[/]")

        return 0

    except Exception as e:
        console.print(f"[red]Error: {e}[/]")
        return 1


def main() -> int:
    from dotenv import load_dotenv
    # Load the single .env at the project root (shared by every pipeline)
    load_dotenv(PACKAGE_DIR.parent / ".env")

    args = build_parser().parse_args()

    if args.command == "index":
        return cmd_index(args)
    elif args.command == "ask":
        return cmd_ask(args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
