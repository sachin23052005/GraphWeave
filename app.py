"""
Hybrid RAG — Unified Web Frontend
==================================

Features:
  - Paste a GitHub URL → clones it into repos/ automatically
  - Index with Semantic, Graph, or Hybrid pipeline
  - Ask questions and get answers with source code + call-graph context

Run from the PROJECT ROOT:
    python app.py
Then open: http://localhost:8000
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
from dataclasses import asdict
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# ── Path setup ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
REPOS_DIR = ROOT / "repos"
REPOS_DIR.mkdir(exist_ok=True)

load_dotenv(ROOT / ".env")

# Make all three pipeline folders importable from the single project venv
for folder in ("Semantic Pipeline", "Graph Pipeline", "Hybrid Pipeline"):
    p = str(ROOT / folder)
    if p not in sys.path:
        sys.path.insert(0, p)

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="Hybrid RAG — Codebase Comprehension")


# ── Request models ────────────────────────────────────────────────────────────
class CloneRequest(BaseModel):
    github_url: str          # https://github.com/owner/repo  or  owner/repo
    force: bool = False      # re-clone even if already exists


class IndexRequest(BaseModel):
    github_url: str = ""     # "https://github.com/owner/repo" or "owner/repo"
    repo_path: str = ""      # optional local path if the repo is already cloned
    force: bool = False      # force re-clone / re-index


class QueryRequest(BaseModel):
    repo: str                # repo name -> auto-selects its stored AST index
    query: str
    pipeline: str            # "semantic" | "graph" | "hybrid" (chosen at query time)
    top_k: int = 5
    depth: int = 5
    model: str = "openai/gpt-4o-mini"


# ── Helpers ───────────────────────────────────────────────────────────────────
# this tells where our ast is going to be stored
def _repo_ast_path(repo_name: str) -> Path:
    """The one canonical AST index for a repository (built once, reused by all pipelines)."""
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    return out_dir / f"{repo_name}_ast.json"


# this is the end point through which app is going to communicate to llm 
def _chat_client():
    """An OpenAI-compatible chat client configured from the root .env."""
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if not base_url and api_key and api_key.startswith("sk-or-"):
        base_url = "https://openrouter.ai/api/v1"
    opts: dict = {"api_key": api_key or "missing-key"}
    if base_url:
        opts["base_url"] = base_url
    from openai import OpenAI
    return OpenAI(**opts)

#
# chahe jaise bhi url likha hoga use format karta hai
def _normalise_github_url(raw: str) -> tuple[str, str]:
    """
    Accept any of:
      https://github.com/owner/repo
      https://github.com/owner/repo.git
      github.com/owner/repo
      owner/repo
    Returns (clone_url, repo_name).
    """
    raw = raw.strip().rstrip("/")
    # Short form: owner/repo
    if re.match(r'^[\w.-]+/[\w.-]+$', raw):
        raw = f"https://github.com/{raw}"
    # Ensure https scheme
    if raw.startswith("github.com/"):
        raw = "https://" + raw
    # Derive repo name from URL
    name = raw.rstrip("/").split("/")[-1]
    if name.endswith(".git"):
        name = name[:-4]
    if not raw.endswith(".git"):
        raw = raw + ".git"
    return raw, name


# ── Background index jobs (live progress for the frontend) ────────────────────
_JOBS: dict[str, dict] = {}
_ANSWER_GRAPHS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()

# we are creating job for indexing purpose like it tracks the indexing in background without halting anything
# and at runtime it shows the output to UI 
def _new_job() -> str:
    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _JOBS[job_id] = {"status": "running", "steps": [], "result": None, "error": None}
    return job_id


def _add_step(job_id: str, message: str):
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id]["steps"].append(message)


def _finish_job(job_id: str, result: dict):
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id]["status"] = "done"
            _JOBS[job_id]["result"] = result


def _fail_job(job_id: str, error: str):
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id]["status"] = "error"
            _JOBS[job_id]["error"] = error


# this is reponsible for indexing 
def _index_repo_sync(repo: Path, force: bool, progress_cb) -> dict:
    """
    Build everything for a repo ONCE: canonical AST JSON + dependency graph + vector index.
    Later queries just pick which pipeline to use against this stored index.
    """
    repo_name = repo.name
    ast_json = _repo_ast_path(repo_name)

    # Already indexed? Skip re-building everything (unless forced).
    if ast_json.exists() and not force:
        from graph_builder import load_graph
        g = load_graph(str(ast_json))
        node_list = sorted(
            [{"name": d.get("name", n.split(":")[-1]),
              "type": d.get("type", "node"),
              "file": d.get("file", "")}
             for n, d in g.graph.nodes(data=True)],
            key=lambda x: x["type"],
        )
        progress_cb("Index already exists — loading stored AST + graph.")
        return {
            "status": "already_indexed", "ast_json": str(ast_json),
            "repo": repo_name,
            "nodes": g.graph.number_of_nodes(),
            "edges": g.graph.number_of_edges(),
            "node_list": node_list[:500],
            "tools": ["tree-sitter-python", "tree-sitter-javascript", "networkx"],
            "message": f"{repo_name} is already indexed — you can ask questions now.",
        }

    # 1) Canonical AST (single source of truth for graph + hybrid).
    from ast_parser import RepoParser
    from graph_builder import DependencyGraph
    progress_cb(f"Parsing {repo_name} with tree-sitter ...")
    rp = RepoParser()
    results = rp.parse_repo(str(repo), progress_cb=progress_cb)
    ast_json.parent.mkdir(parents=True, exist_ok=True)
    with open(ast_json, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    progress_cb(f"Saved AST ({len(results)} files) -> {ast_json.name}")

    # 2) Dependency graph (nodes shown in the UI).
    progress_cb("Building dependency graph (NetworkX) ...")
    g = DependencyGraph()
    g.build_from_analysis([asdict(r) for r in results])
    node_list = sorted(
        [{"name": d.get("name", n.split(":")[-1]),
          "type": d.get("type", "node"),
          "file": d.get("file", "")}
         for n, d in g.graph.nodes(data=True)],
        key=lambda x: x["type"],
    )
    n_nodes, n_edges = g.graph.number_of_nodes(), g.graph.number_of_edges()
    progress_cb(f"Graph built - {n_nodes} nodes, {n_edges} edges.")

    # 3) Vector index (shared by semantic & hybrid). Requires an API key.
    chunks = None
    embedding_model = None
    if os.getenv("OPENAI_API_KEY"):
        from semantic_pipeline import SemanticPipeline
        progress_cb("Initialising Semantic vector index ...")
        sem = SemanticPipeline(collection_name=f"sem-{repo_name}")
        embedding_model = sem.embedding_model
        progress_cb(f"Embedding model: {embedding_model}")
        chunks = sem.index_repository(str(repo), progress_cb=progress_cb)
        progress_cb(f"Vector index complete - {chunks} chunks.")
    else:
        progress_cb("OPENAI_API_KEY not set - skipping vector index (semantic/hybrid unavailable).")

    tools = ["tree-sitter-python", "tree-sitter-javascript", "networkx"]
    if embedding_model:
        tools.append(embedding_model)

    message = (f"Indexed {repo_name}: {len(results)} files, {n_nodes} nodes, {n_edges} edges"
               + (f", {chunks} chunks" if chunks else "") + ".")
    progress_cb(message)
    return {
        "status": "ok", "ast_json": str(ast_json), "repo": repo_name,
        "files_indexed": len(results),
        "nodes": n_nodes, "edges": n_edges,
        "node_list": node_list[:500],
        "chunks_indexed": chunks,
        "embedding_model": embedding_model,
        "tools": tools,
        "message": message,
    }

#Its job is to run the indexing process in the background, report progress, and update the final job status.
def _run_index_job(job_id: str, repo: Path, force: bool):
    try:
        result = _index_repo_sync(repo, force, lambda m: _add_step(job_id, m))
        _finish_job(job_id, result)
    except Exception as e:
        _fail_job(job_id, str(e))



# ── API: clone ────────────────────────────────────────────────────────────────
# download from githb repo 
def _do_clone(clone_url: str, repo_name: str) -> Path:
    """Clone into repos/<repo_name>/. Returns the destination path (existing or new)."""
    dest = REPOS_DIR / repo_name
    if dest.exists():
        return dest
    git_cmd = shutil.which("git")
    if not git_cmd:
        raise RuntimeError("git not found. Install it, e.g. `sudo apt install git` on Ubuntu.")
    try:
        result = subprocess.run(
            [git_cmd, "clone", "--depth", "1", clone_url, str(dest)],
            capture_output=True, text=True, timeout=300,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("git clone timed out (5 min limit).")
    except Exception as e:
        raise RuntimeError(f"git clone failed: {e}")
    if result.returncode != 0:
        err = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"git clone error: {err}")
    return dest

# _do_clone cannot be called from frontend so we need API endpoint which is this
@app.post("/api/clone")
async def api_clone(req: CloneRequest):
    """Clone a GitHub repository into repos/<repo-name>/."""
    try:
        clone_url, repo_name = _normalise_github_url(req.github_url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid GitHub URL: {e}")
    if (REPOS_DIR / repo_name).exists() and not req.force:
        raise HTTPException(status_code=409,
            detail=f"{repo_name} already cloned at repos/{repo_name}. Use force to re-clone.")
    if req.force:
        shutil.rmtree(REPOS_DIR / repo_name, ignore_errors=True)
    try:
        dest = _do_clone(clone_url, repo_name)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"status": "cloned", "repo_path": str(dest), "repo_name": repo_name,
            "message": f"Cloned {repo_name} into repos/{repo_name}/"}


# ── API: list cloned repos ────────────────────────────────────────────────────
#Returns the list of repositories currently available in the local repos/ directory.
@app.get("/api/repos")
async def api_repos():
    """List all repos in the repos/ folder."""
    repos = []
    for d in sorted(REPOS_DIR.iterdir()):
        if d.is_dir() and not d.name.startswith("."):
            repos.append({"name": d.name, "path": str(d)})
    return repos


# ── API: full dependency graph for a repo ─────────────────────────────────────
# Provides graph information for a particular repository to the frontend.
@app.get("/api/graph/{repo}")
async def api_graph(repo: str):
    """Return the full AST-derived graph {nodes, links} for a repository."""
    repo = repo.strip().rstrip("/")
    repo_name = Path(repo).name if ("/" in repo or "\\" in repo) else repo
    ast_json = _repo_ast_path(repo_name)
    if not ast_json.exists():
        raise HTTPException(status_code=404,
            detail=f"'{repo_name}' isn't indexed yet — clone & index it first.")

    from graph_builder import load_graph
    g = load_graph(str(ast_json))

    nodes = []
    for n, d in g.graph.nodes(data=True):
        nodes.append({
            "id": n,
            "name": d.get("name") or n.split(":")[-1],
            "type": d.get("type", "node"),
            "file": d.get("file", ""),
        })

    links = []
    seen = set()
    for u, v, d in g.graph.edges(data=True):
        key = f"{u}\u0000{v}\u0000{d.get('relation', '')}"
        if key in seen:
            continue
        seen.add(key)
        links.append({"source": u, "target": v, "relation": d.get("relation", "")})

    counts = {}
    for n in nodes:
        counts[n["type"]] = counts.get(n["type"], 0) + 1

    return {"repo": repo_name, "nodes": nodes, "links": links, "counts": counts}


# ── API: index ────────────────────────────────────────────────────────────────
# Receives an indexing request from the frontend and starts the repository indexing process.
@app.post("/api/index")
async def api_index(req: IndexRequest):
    """Clone the repo if needed, then build its single index in the background."""
    repo: Path | None = None
    if req.repo_path:
        repo = Path(req.repo_path).expanduser().resolve()
        if not repo.is_dir():
            raise HTTPException(status_code=400, detail=f"Repository folder not found: {repo}")
    elif req.github_url:
        try:
            clone_url, repo_name = _normalise_github_url(req.github_url)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid GitHub URL: {e}")
        if req.force:
            shutil.rmtree(REPOS_DIR / repo_name, ignore_errors=True)
        try:
            repo = _do_clone(clone_url, repo_name)
        except RuntimeError as e:
            raise HTTPException(status_code=500, detail=str(e))
    else:
        raise HTTPException(status_code=400, detail="Provide a github_url or repo_path.")

    job_id = _new_job()
    threading.Thread(target=_run_index_job, args=(job_id, repo, req.force), daemon=True).start()
    return {"job_id": job_id, "status": "running", "repo_name": repo.name}


# this is for indexing status check 
@app.get("/api/jobs/{job_id}")
async def api_job(job_id: str):
    """Poll the status / steps / result of a background index job."""
    with _JOBS_LOCK:
        job = dict(_JOBS.get(job_id) or {})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/answer-graphs/{graph_id}")
async def api_answer_graph(graph_id: str):
    """Return the answer-scoped graph associated with a generated answer."""
    with _JOBS_LOCK:
        graph_json = _ANSWER_GRAPHS.get(graph_id)
    if graph_json is None:
        raise HTTPException(status_code=404, detail="Answer graph not found. Generate a new answer.")
    return graph_json


# ── API: ask ──────────────────────────────────────────────────────────────────
# Converts a semantic search result into a structured source-code information format.
def _source(match: dict) -> dict:
    meta = match.get("metadata") or {}
    return {
        "file": meta.get("file", "?"),
        "line": meta.get("line", meta.get("start_line", "?")),
        "end_line": meta.get("end_line", "?"),
        "distance": match.get("distance"),
        "snippet": (match.get("content") or "")[:800],
    }


def _impact_graph_for_sources(graph_builder, sources: list[dict], depth: int) -> dict:
    """Build a focused impact graph around explicitly named source functions or classes."""
    graph = graph_builder.graph
    targets = set()
    for source in sources:
        name = str(source.get("name", "")).casefold()
        if not name:
            continue
        source_file = str(source.get("file", "")).replace("\\", "/").rsplit("/", 1)[-1]
        for node_id, data in graph.nodes(data=True):
            node_file = str(data.get("file", "")).replace("\\", "/").rsplit("/", 1)[-1]
            if str(data.get("name", "")).casefold() == name and (not source_file or node_file == source_file):
                targets.add(node_id)

    scoped_ids = set(targets)
    for target in targets:
        scoped_ids.update(
            node_id for node_id in graph_builder.get_impact_radius(target, depth=depth)
            if graph.nodes[node_id].get("type") != "file"
        )

    nodes = [
        {
            "id": node_id,
            "label": graph.nodes[node_id].get("name", str(node_id).split(":")[-1]),
            "type": graph.nodes[node_id].get("type", "node"),
            "file": graph.nodes[node_id].get("file", ""),
        }
        for node_id in scoped_ids
    ]
    edges = [
        {"source": source, "target": target, "relation": data.get("relation", "")}
        for source, target, data in graph.edges(data=True)
        if source in scoped_ids and target in scoped_ids
    ]
    return {"nodes": nodes, "edges": edges}


# Finds additional source code for functions or classes explicitly mentioned in the user's question.
def _function_source_augment(repo_name: str, query: str) -> list:
    """
    Pull the EXACT source of any function/class named in the query straight
    from the stored AST + source files. This guarantees the model actually sees
    the function it's asked about, even if vector retrieval narrowly misses it.
    """
    ast_json = _repo_ast_path(repo_name)
    if not ast_json.exists():
        return []
    try:
        with open(ast_json, "r") as f:
            data = json.load(f)
    except Exception:
        return []

    # name -> [(file_path, start, end)]
    index: dict[str, list] = {}
    for fa in data:
        for fn in fa.get("functions", []):
            index.setdefault(fn["name"].lower(), []).append((fa["file_path"], fn["line"], fn["end_line"]))
        for cls in fa.get("classes", []):
            index.setdefault(cls["name"].lower(), []).append((fa["file_path"], cls["line"], cls["end_line"]))

    words = re.findall(r"\b[A-Za-z_]\w{2,}\b", query)
    hits, seen = [], set()
    for w in words:
        ranges = index.get(w.lower())
        if not ranges or w.lower() in seen:
            continue
        seen.add(w.lower())
        file_path, start, end = ranges[0]
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.read().splitlines()
            body = "\n".join(lines[start - 1:end])[:1600]
            if body.strip():
                hits.append({
                    "file": Path(file_path).name,
                    "name": w,
                    "line": start,
                    "end_line": max(end, start + 1),
                    "distance": None,
                    "snippet": body,
                })
        except Exception:
            continue
    return hits[:3]

# generates answers from semantic and graph 
def _hybrid_llm(graph_ctx: str, sources: list, query: str, model: str) -> str:
    """Fuse structural graph context + semantic source snippets into one LLM call."""
    src_text = "\n\n".join(
        f"[Source: {s['file']} lines {s['line']}-{s['end_line']}]\n{s['snippet']}"
        for s in sources
    ) or "(No matching source snippets found.)"
    system = (
        "You are a Hybrid RAG assistant for codebases. You have two kinds of evidence:\n"
        "1) STRUCTURAL GRAPH DATA - the code's architecture (call paths, dependencies, risk).\n"
        "2) SOURCE SNIPPETS - actual implementation code.\n"
        "Use the GRAPH for 'what breaks / who calls / dependencies' questions and the SOURCE "
        "for 'how does it work' questions. Never invent dependencies that are not in the graph. "
        "Cite file paths and line ranges. Format your answer using Markdown."
    )
    user = (f"[STRUCTURAL GRAPH DATA]\n{graph_ctx}\n\n"
            f"[SOURCE SNIPPETS]\n{src_text}\n\n"
            f"[QUESTION]\n{query}")
    client = _chat_client()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=0.2,
    )
    return response.choices[0].message.content


# main question answering 
# recieves input(questions which pipeline etc ) processes it and return genarated answer 
@app.post("/api/ask")
async def api_ask(req: QueryRequest):
    """Ask with any pipeline — the stored index for the repo is auto-selected by name."""
    pipeline = req.pipeline.lower()
    repo = req.repo.strip().rstrip("/")
    repo_name = Path(repo).name if ("/" in repo or "\\" in repo) else repo
    ast_json = _repo_ast_path(repo_name)

    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=400,
            detail="OPENAI_API_KEY not set. Open .env at the project root and add your key.")

    if not ast_json.exists():
        raise HTTPException(status_code=400,
            detail=f"'{repo_name}' isn't indexed yet — clone & index it first.")

    try:
        if pipeline == "semantic":
            from semantic_pipeline import SemanticPipeline
            p = SemanticPipeline(collection_name=f"sem-{repo_name}")
            p.model = req.model  # honour the UI model setting
            aug = _function_source_augment(repo_name, req.query)
            extra = [{"file": a["file"], "line": a["line"], "end_line": a["end_line"],
                      "snippet": a["snippet"]} for a in aug] or None
            answer, matches = p.answer(req.query, top_k=req.top_k, extra_sources=extra)
            return {"pipeline": "semantic", "answer": answer,
                    "sources": aug + [_source(m) for m in matches],
                    "model": p.model, "embedding_model": getattr(p, "embedding_model", None),
                    "graph_context": None, "graph_json": None}

        if pipeline == "graph":
            from graph_pipeline import GraphRAGPipeline
            p = GraphRAGPipeline(ast_json_path=str(ast_json), model=req.model)
            p.model = req.model
            answer, graph_ctx, pipeline_data = p.answer_query(req.query, depth=req.depth)
            return {"pipeline": "graph", "answer": answer, "sources": [],
                    "model": p.model, "embedding_model": None,
                    "graph_context": graph_ctx,
                    "graph_json": pipeline_data.get("graph_json")}

        if pipeline == "hybrid":
            from semantic_pipeline import SemanticPipeline
            from graph_pipeline import GraphRAGPipeline
            sem = SemanticPipeline(collection_name=f"sem-{repo_name}")
            matches = sem.search(req.query, top_k=req.top_k)
            aug = _function_source_augment(repo_name, req.query)
            combined = aug + [_source(m) for m in matches]
            gp = GraphRAGPipeline(ast_json_path=str(ast_json), model=req.model)
            gp.model = req.model
            graph_ctx, graph_json = gp.get_graph_context(req.query, depth=req.depth)
            impact_graph = _impact_graph_for_sources(gp.graph_builder, combined, req.depth)
            if impact_graph["nodes"]:
                graph_json = impact_graph
            answer = _hybrid_llm(graph_ctx, combined, req.query, req.model)
            graph_id = uuid.uuid4().hex
            with _JOBS_LOCK:
                _ANSWER_GRAPHS[graph_id] = graph_json
                while len(_ANSWER_GRAPHS) > 100:
                    del _ANSWER_GRAPHS[next(iter(_ANSWER_GRAPHS))]
            return {"pipeline": "hybrid", "answer": answer,
                    "sources": combined,
                    "model": req.model,
                    "embedding_model": getattr(sem, "embedding_model", None),
                    "graph_context": graph_ctx, "graph_json": graph_json,
                    "graph_id": graph_id}

        raise HTTPException(status_code=400, detail=f"Unknown pipeline: {pipeline}")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── API: list indexed AST JSONs ───────────────────────────────────────────────
 # returns the available JSON result which is stored in results/
@app.get("/api/results")
async def api_results():
    results_dir = ROOT / "results"
    if not results_dir.exists():
        return []
    return [
        {"name": f.name, "path": str(f), "size_kb": round(f.stat().st_size / 1024, 1)}
        for f in sorted(results_dir.glob("*.json"))
    ]


# ── Single-Page Frontend HTML ─────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index_page():
    return HTMLResponse(content=FRONTEND_HTML)


FRONTEND_HTML = (ROOT / "web" / "index.html").read_text(encoding="utf-8")


# ── Graph explorer page ───────────────────────────────────────────────────────
@app.get("/graph", response_class=HTMLResponse)
async def graph_page():
    return HTMLResponse(content=(ROOT / "web" / "graph.html").read_text(encoding="utf-8"))




# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Hybrid RAG — Codebase Comprehension")
    print("  Open in browser: http://localhost:8000")
    print("=" * 60)
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
