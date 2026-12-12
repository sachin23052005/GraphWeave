"""
Graph Pipeline CLI
==================

Commands:
    index   Parse a repository and save the AST JSON.
    ask     Ask a structural question using the Graph RAG pipeline.
    graph   Show graph statistics (node/edge counts, top nodes by in-degree).

Examples:
    python cli.py index repositories/flask
    python cli.py index repositories/flask --output results/flask_ast.json

    python cli.py ask results/flask_ast.json "What breaks if I change dispatch_request?"
    python cli.py ask results/flask_ast.json "What does process_response depend on?" --depth 3

    python cli.py graph results/flask_ast.json
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent

# Ensure sibling modules (ast_parser, graph_builder, graph_pipeline, query_router)
# are importable regardless of which directory the user invokes python from.
import sys as _sys
if str(PACKAGE_DIR) not in _sys.path:
    _sys.path.insert(0, str(PACKAGE_DIR))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Graph RAG Pipeline — structural codebase analysis via AST + NetworkX."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- index ---
    idx = sub.add_parser("index", help="Parse a Python/JavaScript repo and save the AST JSON.")
    idx.add_argument("repository", type=Path, help="Path to the repository to parse.")
    idx.add_argument(
        "--output", type=Path, default=None,
        help="Where to save the AST JSON (default: results/<repo_name>_ast.json).",
    )

    # --- ask ---
    ask = sub.add_parser("ask", help="Ask a structural question about the codebase.")
    ask.add_argument("ast_json", type=Path, help="Path to the AST JSON file.")
    ask.add_argument("query", nargs="+", help="Your question.")
    ask.add_argument("--model", default="gpt-4o-mini", help="OpenAI model to use.")
    ask.add_argument("--depth", type=int, default=5, help="Max graph traversal depth.")

    # --- graph ---
    grp = sub.add_parser("graph", help="Print graph statistics.")
    grp.add_argument("ast_json", type=Path, help="Path to the AST JSON file.")
    grp.add_argument("--top", type=int, default=10, help="Show top N most-called nodes.")

    return parser


def cmd_index(args) -> int:
    from ast_parser import RepoParser
    from rich.console import Console

    console = Console()
    repo_path = args.repository.expanduser().resolve()
    if not args.repository.is_absolute():
        repo_path = (PACKAGE_DIR / args.repository).resolve()

    if not repo_path.is_dir():
        console.print(f"[red]Repository not found: {repo_path}[/]")
        return 1

    output = args.output
    if output is None:
        out_dir = PACKAGE_DIR / "results"
        out_dir.mkdir(exist_ok=True)
        output = out_dir / f"{repo_path.name}_ast.json"
    else:
        output = Path(output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold cyan]Indexing:[/] {repo_path}")

    with console.status("Parsing Python files ..."):
        parser = RepoParser()
        results = parser.parse_repo(str(repo_path))

    total_funcs = sum(len(r.functions) for r in results)
    total_classes = sum(len(r.classes) for r in results)

    with open(output, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)

    console.print(f"[bold green]Done.[/] Parsed [cyan]{len(results)}[/] files, "
                  f"[cyan]{total_funcs}[/] functions, [cyan]{total_classes}[/] classes.")
    console.print(f"AST saved to [dim]{output}[/]")
    console.print(f"\nNext: python cli.py ask {output} \"Your question\"")
    return 0


def cmd_ask(args) -> int:
    from graph_pipeline import GraphRAGPipeline
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel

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
        pipeline = GraphRAGPipeline(ast_json_path=str(ast_json), model=args.model)
        answer, graph_ctx, pipeline_data = pipeline.answer_query(query)

        console.print()
        console.print(Panel(query, title="Question", border_style="cyan", padding=(0, 1)))
        console.print(Panel(Markdown(answer), title="Graph RAG Answer", border_style="green", padding=(1, 2)))

        if "No structural graph data" not in graph_ctx:
            console.print("\n[bold yellow]Graph context used:[/]")
            console.print(f"[dim]{graph_ctx}[/]")
        else:
            console.print("\n[yellow]⚠ No graph nodes matched this query.[/]")

        return 0

    except Exception as e:
        console.print(f"[red]Error: {e}[/]")
        return 1


def cmd_graph(args) -> int:
    from graph_builder import load_graph
    from rich.console import Console
    from rich.table import Table
    import networkx as nx

    console = Console()

    ast_json = args.ast_json.expanduser()
    if not ast_json.is_absolute():
        ast_json = (PACKAGE_DIR / ast_json).resolve()

    try:
        with console.status("Loading graph ..."):
            builder = load_graph(str(ast_json))

        g = builder.graph
        console.print(f"[bold cyan]Graph loaded.[/]")
        console.print(f"  Nodes : {g.number_of_nodes()}")
        console.print(f"  Edges : {g.number_of_edges()}")

        # Node type breakdown
        type_counts: dict[str, int] = {}
        for _, data in g.nodes(data=True):
            t = data.get("type", "unknown")
            type_counts[t] = type_counts.get(t, 0) + 1
        for t, count in sorted(type_counts.items()):
            console.print(f"  {t.capitalize():12s}: {count}")

        # Top N by in-degree
        top_n = args.top
        in_degrees = sorted(g.in_degree(), key=lambda x: x[1], reverse=True)[:top_n]

        table = Table(title=f"Top {top_n} Most-Called Nodes", show_lines=True)
        table.add_column("Type", style="dim")
        table.add_column("Node", style="cyan")
        table.add_column("In-degree", style="yellow", justify="right")

        for node, deg in in_degrees:
            node_type = g.nodes[node].get("type", "?")
            table.add_row(node_type, node, str(deg))

        console.print(table)
        return 0

    except Exception as e:
        console.print(f"[red]Error: {e}[/]")
        return 1


def main() -> int:
    # Load .env from the project root (one level up)
    from dotenv import load_dotenv
    load_dotenv(PACKAGE_DIR.parent / ".env")

    args = build_parser().parse_args()

    if args.command == "index":
        return cmd_index(args)
    elif args.command == "ask":
        return cmd_ask(args)
    elif args.command == "graph":
        return cmd_graph(args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
