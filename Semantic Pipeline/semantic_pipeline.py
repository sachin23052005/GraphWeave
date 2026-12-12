import hashlib
import os
import re
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI


PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent
load_dotenv(ROOT_DIR / ".env")

# Shared OpenAI text-embedding-3-small embedding function lives at the project root.
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from embedding_client import OpenAIEmbeddingFunction

DEFAULT_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".go", ".rs",
    ".c", ".h", ".cpp", ".hpp", ".cs", ".rb", ".php", ".swift",
    ".kt", ".kts", ".scala", ".md", ".html", ".css", ".json", ".yaml",
    ".yml", ".toml",
}
EXCLUDED_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".idea", ".vscode", "dist", "build", "target", "vendor",
}

# this is responsible for storing sepearte repo and not conflicting them  
def collection_for_repository(repo_path: str | Path) -> str:
    """Return a stable, Chroma-compatible collection name for a repository."""
    resolved = Path(repo_path).expanduser().resolve()
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", resolved.name).strip("-_").lower()
    slug = (slug or "codebase")[:40]
    suffix = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    return f"repo-{slug}-{suffix}"

# converting into chunks
def code_chunks(
    repo_path: str | Path,
    chunk_lines: int = 80,
    overlap: int = 10,
    extensions: set[str] | None = None,
):
    """Yield source snippets with file and line metadata without external parsers."""
    root = Path(repo_path).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository directory not found: {root}")
    if chunk_lines < 1 or overlap < 0 or overlap >= chunk_lines:
        raise ValueError("chunk_lines must be positive and overlap must be smaller than chunk_lines")

    allowed_extensions = extensions or DEFAULT_EXTENSIONS
    for current, directories, filenames in os.walk(root):
        directories[:] = sorted(name for name in directories if name not in EXCLUDED_DIRS)
        for filename in sorted(filenames):
            file_path = Path(current) / filename
            if file_path.suffix.lower() not in allowed_extensions:
                continue
            try:
                lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue

            relative_path = file_path.relative_to(root).as_posix()
            step = chunk_lines - overlap
            for start in range(0, len(lines), step):
                end = min(start + chunk_lines, len(lines))
                content = "\n".join(lines[start:end]).strip()
                if content:
                    yield {
                        "id": f"{relative_path}:{start + 1}:{hashlib.sha1(content.encode('utf-8')).hexdigest()[:12]}",
                        "content": content,
                        "metadata": {
                            "file": relative_path,
                            "start_line": start + 1,
                            "end_line": end,
                            "repository": str(root),
                        },
                    }
                if end == len(lines):
                    break


class SemanticPipeline:
    def __init__(self, collection_name: str, model: str = "gpt-4o-mini"):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Add it to .env at the project root."
            )
        is_openrouter = api_key.startswith("sk-or-")
        base_url = os.getenv("OPENAI_BASE_URL")
        if not base_url and is_openrouter:
            base_url = "https://openrouter.ai/api/v1"
        client_options = {"api_key": api_key}
        if base_url:
            client_options["base_url"] = base_url
        self.client = OpenAI(**client_options)
        self.model = os.getenv("CHAT_MODEL", "openai/gpt-4o-mini" if is_openrouter else model)

        # Real embeddings via OpenAI text-embedding-3-small (key/base URL from .env)
        self._ef = OpenAIEmbeddingFunction()
        self.embedding_model = self._ef.model

        chroma = chromadb.PersistentClient(path=str(ROOT_DIR / "chroma_data"))
        self.collection = chroma.get_or_create_collection(
            name=collection_name,
            embedding_function=self._ef,
        )

    def index_repository(
        self,
        repo_path: str | Path,
        chunk_lines: int = 80,
        overlap: int = 10,
        progress_cb=None,
    ) -> int:
        if progress_cb:
            progress_cb("Scanning repository for supported source files ...")
        chunks = list(code_chunks(repo_path, chunk_lines=chunk_lines, overlap=overlap))
        if not chunks:
            raise ValueError(f"No supported source files found in {Path(repo_path).resolve()}")

        repository = str(Path(repo_path).expanduser().resolve())
        self.collection.delete(where={"repository": repository})

        if progress_cb:
            progress_cb(f"Chunked source into {len(chunks)} snippets")
        total = len(chunks)
        for offset in range(0, total, 50):
            batch = chunks[offset : offset + 50]
            self.collection.upsert(
                ids=[chunk["id"] for chunk in batch],
                documents=[chunk["content"] for chunk in batch],
                metadatas=[chunk["metadata"] for chunk in batch],
            )
            if progress_cb:
                done = min(offset + 50, total)
                progress_cb(
                    f"Embedding with {self.embedding_model} and storing chunks ({done}/{total})"
                )
        return total

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.collection.count() == 0:
            return []
        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.collection.count()),
        )
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results.get("distances", [[]])[0]
        return [
            {"content": document, "metadata": metadata, "distance": distance}
            for document, metadata, distance in zip(documents, metadatas, distances)
        ]

    def answer(self, query: str, top_k: int = 5, extra_sources=None) -> tuple[str, list[dict]]:
        matches = self.search(query, top_k=top_k)

        parts = []
        for s in (extra_sources or []):  # guaranteed-exact function/class sources
            parts.append(
                f"[EXACT SOURCE: {s.get('file', '?')} lines "
                f"{s.get('line', '?')}-{s.get('end_line', '?')}]\n{s.get('snippet', '')}"
            )
        for m in matches:
            parts.append(
                f"[Source: {m['metadata']['file']}, lines "
                f"{m['metadata']['start_line']}-{m['metadata']['end_line']}]\n"
                f"{m['content']}"
            )
        if not parts:
            raise ValueError("This repository has no indexed code. Run the index command first.")
        context = "\n\n".join(parts)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You answer questions about a codebase using only the retrieved source snippets. "
                        "Do not invent behavior or dependencies. If the snippets do not establish an answer, "
                        "say so. Cite relevant file paths and line ranges for factual claims."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Retrieved source snippets:\n{context}\n\nQuestion: {query}",
                },
            ],
            temperature=0,
        )
        return response.choices[0].message.content or "", matches