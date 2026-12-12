import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit


PACKAGE_DIR = Path(__file__).resolve().parent
LANGUAGE_BY_SUFFIX = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".ts": "typescript",
    ".tsx": "typescript", ".java": "java", ".go": "go", ".rs": "rust", ".c": "c",
    ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".cs": "csharp", ".rb": "ruby",
    ".php": "php", ".swift": "swift", ".kt": "kotlin", ".kts": "kotlin",
    ".scala": "scala", ".md": "markdown", ".html": "html", ".css": "css",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clone a repository, index its source, and ask semantic questions."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    clone_parser = commands.add_parser("clone", help="Download a Git repository into ./repositories.")
    clone_parser.add_argument("url", help="HTTPS, SSH, or Git URL of the repository.")

    index_parser = commands.add_parser("index", help="Create or refresh a repository's semantic index.")
    index_parser.add_argument("repository", type=Path, help="Repository path (relative paths use this folder).")
    index_parser.add_argument("--chunk-lines", type=int, default=80)
    index_parser.add_argument("--overlap", type=int, default=10)

    ask_parser = commands.add_parser("ask", help="Retrieve relevant code and generate an answer.")
    ask_parser.add_argument("repository", type=Path, help="Repository path used when indexing.")
    ask_parser.add_argument("query", nargs="+", help="Question about the repository.")
    ask_parser.add_argument("--top-k", type=int, default=5)
    ask_parser.add_argument("--model", default="gpt-4o-mini")
    return parser


def repository_path(path: Path) -> Path:
    resolved = path.expanduser()
    if not resolved.is_absolute():
        resolved = PACKAGE_DIR / resolved
    return resolved.resolve()


def clone_repository(url: str) -> Path:
    if url.startswith("git@"):
        remote_path = url.split(":", 1)[-1]
    else:
        parsed = urlsplit(url)
        if parsed.scheme not in {"https", "http", "ssh", "git"} or not parsed.netloc:
            raise ValueError("Provide a valid HTTPS, SSH, or Git repository URL.")
        remote_path = parsed.path

    repository_name = Path(remote_path.rstrip("/")).name
    if repository_name.endswith(".git"):
        repository_name = repository_name[:-4]
    if not re.fullmatch(r"[A-Za-z0-9._-]+", repository_name) or repository_name in {".", ".."}:
        raise ValueError("Could not determine a safe repository name from that URL.")

    target = PACKAGE_DIR / "repositories" / repository_name
    if target.exists():
        raise FileExistsError(f"{target} already exists; choose another name or remove it first.")
    target.parent.mkdir(parents=True, exist_ok=True)

    environment = os.environ.copy()
    environment["GIT_TERMINAL_PROMPT"] = "0"
    try:
        subprocess.run(
            ["git", "clone", url, str(target)],
            cwd=PACKAGE_DIR,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=environment,
        )
    except FileNotFoundError as error:
        raise RuntimeError("Git is not installed or is not available on PATH.") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError("Git clone failed. Check the URL and your repository access.") from error
    return target


def display_results(console, query: str, answer: str, matches: list[dict]) -> None:
    from rich import box
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.syntax import Syntax
    from rich.table import Table
    from rich.text import Text

    console.print()
    console.print(Panel.fit(query, title="Question", border_style="cyan", padding=(0, 1)))
    console.print(Panel(Markdown(answer), title="Answer", border_style="green", padding=(1, 2)))

    if not matches:
        console.print("[dim]No source snippets were retrieved.[/dim]")
        return

    sources = Table(title=f"Retrieved sources ({len(matches)})", box=box.SIMPLE_HEAVY, show_lines=True)
    sources.add_column("#", style="dim", justify="right", width=3)
    sources.add_column("Source", style="cyan")
    sources.add_column("Lines", style="yellow", justify="right")
    sources.add_column("Distance", style="dim", justify="right")
    for index, match in enumerate(matches, start=1):
        metadata = match["metadata"]
        distance = match.get("distance")
        sources.add_row(
            str(index),
            metadata["file"],
            f"{metadata['start_line']}-{metadata['end_line']}",
            f"{distance:.3f}" if distance is not None else "n/a",
        )
    sources.caption = "Lower vector distance means a closer semantic match."
    console.print(sources)

    for index, match in enumerate(matches, start=1):
        metadata = match["metadata"]
        path = Path(metadata["file"])
        language = LANGUAGE_BY_SUFFIX.get(path.suffix.lower(), "text")
        code = Syntax(
            match["content"],
            language,
            line_numbers=True,
            start_line=metadata["start_line"],
            word_wrap=True,
            indent_guides=True,
        )
        distance = match.get("distance")
        subtitle = f"Lines {metadata['start_line']}-{metadata['end_line']}"
        if distance is not None:
            subtitle += f"  |  distance {distance:.3f}"
        console.print(
            Panel(
                code,
                title=Text(f"[{index}] {metadata['file']}"),
                subtitle=subtitle,
                border_style="blue",
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.command == "clone":
            target = clone_repository(args.url)
            print(f"Cloned repository to {target.relative_to(PACKAGE_DIR)}")
            print(f"Next: python cli.py index {target.relative_to(PACKAGE_DIR)}")
            return 0

        from semantic_pipeline import SemanticPipeline, collection_for_repository

        repo_path = repository_path(args.repository)
        if not repo_path.is_dir():
            raise NotADirectoryError(f"Repository directory not found: {repo_path}")
        collection_name = collection_for_repository(repo_path)
        pipeline = SemanticPipeline(collection_name=collection_name, model=getattr(args, "model", "gpt-4o-mini"))
        from rich.console import Console

        console = Console()
        if args.command == "index":
            with console.status("Chunking source and generating embeddings..."):
                count = pipeline.index_repository(
                    repo_path,
                    chunk_lines=args.chunk_lines,
                    overlap=args.overlap,
                )
            console.print(f"[bold green]Index complete[/]  [cyan]{count}[/] chunks from [dim]{repo_path}[/]")
            return 0

        query = " ".join(args.query)
        with console.status("Searching code and generating an answer..."):
            answer, matches = pipeline.answer(query, top_k=args.top_k)
        display_results(console, query, answer, matches)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"Pipeline failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())