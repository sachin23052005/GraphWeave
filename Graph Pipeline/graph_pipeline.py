"""
Graph RAG Pipeline
==================

A purely structural RAG pipeline. It is completely blind to the actual source
code text — it only knows the architecture: who calls whom, what inherits what,
what lives in which file.

This makes it excellent for questions like:
  - "What breaks if I change X?"
  - "What does function Y depend on?"
  - "What calls authenticate_user?"

It answers NOTHING about internal logic (for that, use Semantic or Hybrid).

Usage:
    pipeline = GraphRAGPipeline(ast_json_path="results/flask_ast.json")
    answer, graph_ctx, pipeline_data = pipeline.answer_query(
        "What is affected if I change dispatch_request?"
    )
"""

import os
import re
import difflib
from pathlib import Path

import networkx as nx
from openai import OpenAI
from dotenv import load_dotenv

# Load .env from the project root (one level up from this folder)
PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent
load_dotenv(ROOT_DIR / ".env")

# Ensure sibling modules are importable regardless of the working directory
import sys as _sys
if str(PACKAGE_DIR) not in _sys.path:
    _sys.path.insert(0, str(PACKAGE_DIR))

from graph_builder import DependencyGraph, load_graph
from query_router import LLMQueryRouter


# =============================================================================
# GRAPH SEARCH HELPERS
# =============================================================================

def extract_target_node(query: str, builder: DependencyGraph, router_words: list = None) -> list[str]:
    """
    Map a natural language query to graph node IDs using:
    1. Exact name match
    2. Fuzzy match (difflib, cutoff 0.85)
    3. Substring match
    Falls back to raw word extraction from the query if router_words fail.
    """
    # Build a name → [node_id, ...] index
    name_to_nodes: dict[str, list[str]] = {}
    for node, data in builder.graph.nodes(data=True):
        name = data.get("name")
        if name:
            name_to_nodes.setdefault(name, []).append(node)

    available_names = list(name_to_nodes.keys())
    potential_nodes: set[str] = set()

    def search_words(words: list[str]):
        for word in words:
            word = word.lower()
            if word in name_to_nodes:
                potential_nodes.update(name_to_nodes[word])
            else:
                # Fuzzy match
                matches = difflib.get_close_matches(word, available_names, n=2, cutoff=0.85)
                for m in matches:
                    potential_nodes.update(name_to_nodes[m])
                # Substring
                for name in available_names:
                    if len(word) > 3 and word in name.lower():
                        potential_nodes.update(name_to_nodes[name])

    # Try router words first
    if router_words:
        search_words(router_words)

    # Fallback to raw extraction from the query
    if not potential_nodes:
        raw_words = re.findall(r'\b[a-zA-Z_]\w{3,}\b', query)
        search_words(raw_words)

    return list(potential_nodes)


def determine_search_direction(query: str, router_dir: str = "none") -> str:
    """
    Determine graph traversal direction from the query.
    Returns 'backward', 'forward', or 'both'.
    """
    if router_dir in ("backward", "forward", "both"):
        return router_dir

    q = query.lower()
    impact_kw = ["affect", "change", "impact", "modify", "break", "calls"]
    depend_kw = ["depend", "use", "call", "inside"]

    # "what calls X" → backward
    if re.search(r'calls?\s+\w+', q) and not re.search(r'does\s+\w+\s+call', q):
        return "backward"

    if any(w in q for w in impact_kw):
        return "backward"
    if any(w in q for w in depend_kw):
        return "forward"
    return "both"


def get_context_string_for_llm(node_name: str, impact_paths: list, dep_paths: list, risk: str) -> str:
    """
    Format graph traversal results as a plain-text block for injection
    into the LLM prompt.
    """
    ctx = f"STRUCTURAL GRAPH DATA FOR: {node_name}\n"
    ctx += f"Architectural Risk Level: {risk}\n"
    if impact_paths:
        ctx += "Components that CALL this (impact if changed):\n"
        for p in impact_paths:
            ctx += f"  - {p}\n"
    if dep_paths:
        ctx += "This function DEPENDS ON:\n"
        for p in dep_paths:
            ctx += f"  - {p}\n"
    return ctx


# =============================================================================
# GRAPH RAG PIPELINE
# =============================================================================

class GraphRAGPipeline:
    """
    Structural-only RAG pipeline. No vector search, no source code text.
    Pure graph traversal → LLM generation.
    """

    def __init__(self, ast_json_path: str, model: str = "gpt-4o-mini"):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found. Add it to .env at the project root."
            )

        base_url = os.getenv("OPENAI_BASE_URL")
        # Auto-set OpenRouter base URL if key is an OpenRouter key
        if not base_url and api_key.startswith("sk-or-"):
            base_url = "https://openrouter.ai/api/v1"

        client_opts = {"api_key": api_key}
        if base_url:
            client_opts["base_url"] = base_url

        self.client = OpenAI(**client_opts)

        # Use CHAT_MODEL from env, fall back to the caller's model arg
        self.model = os.getenv("CHAT_MODEL", model)

        print(f"[*] Loading dependency graph from {ast_json_path} ...")
        self.graph_builder = load_graph(ast_json_path)
        self.router = LLMQueryRouter()

    # ------------------------------------------------------------------
    # Graph context extraction
    # ------------------------------------------------------------------

    def get_graph_context(self, query: str, depth: int = 5) -> tuple[str, dict]:
        """
        Run query intent extraction + graph traversal.
        Returns (plain-text context for LLM, graph JSON for UI visualisation).
        """
        intent = self.router.extract_intent(query)
        target_nodes = extract_target_node(
            query, self.graph_builder, router_words=intent.get("target_nodes", [])
        )

        graph_json: dict = {"nodes": [], "edges": []}
        added_nodes: set[str] = set()
        added_edges: set[str] = set()

        def add_node(n: str):
            if n not in added_nodes:
                added_nodes.add(n)
                data = self.graph_builder.graph.nodes.get(n, {})
                graph_json["nodes"].append({
                    "id": n,
                    "label": data.get("name", n.split(":")[-1]),
                    "type": data.get("type", "node"),
                    "file": data.get("file", ""),
                })

        def add_edge(u: str, v: str):
            eid = f"{u}->{v}"
            if eid not in added_edges:
                added_edges.add(eid)
                graph_json["edges"].append({"source": u, "target": v})

        if not target_nodes:
            return "No structural graph data found for this query.", graph_json

        direction = determine_search_direction(query, router_dir=intent.get("direction", "none"))
        all_contexts = []

        for target in target_nodes:
            add_node(target)
            in_degree = self.graph_builder.graph.in_degree(target)
            risk = "HIGH" if in_degree > 5 else ("MEDIUM" if in_degree > 2 else "LOW")

            impact_paths: list[str] = []
            dep_paths: list[str] = []

            if direction in ("backward", "both"):
                impact = self.graph_builder.get_impact_radius(target, depth=depth)
                for imp_node in impact:
                    if self.graph_builder.graph.nodes[imp_node].get("type") == "file":
                        continue
                    try:
                        path_nodes = nx.shortest_path(
                            self.graph_builder.graph, source=imp_node, target=target
                        )
                        path_str = " -> ".join(p.split(":")[-1] for p in path_nodes)
                        for i in range(len(path_nodes) - 1):
                            add_node(path_nodes[i])
                            add_node(path_nodes[i + 1])
                            add_edge(path_nodes[i], path_nodes[i + 1])
                    except Exception:
                        path_str = imp_node.split(":")[-1]
                        add_node(imp_node)
                        add_edge(imp_node, target)
                    impact_paths.append(path_str)

            if direction in ("forward", "both"):
                deps = self.graph_builder.get_dependencies(target, depth=depth)
                for dep_node in deps:
                    if self.graph_builder.graph.nodes[dep_node].get("type") == "file":
                        continue
                    try:
                        path_nodes = nx.shortest_path(
                            self.graph_builder.graph, source=target, target=dep_node
                        )
                        path_str = " -> ".join(p.split(":")[-1] for p in path_nodes)
                        for i in range(len(path_nodes) - 1):
                            add_node(path_nodes[i])
                            add_node(path_nodes[i + 1])
                            add_edge(path_nodes[i], path_nodes[i + 1])
                    except Exception:
                        path_str = dep_node.split(":")[-1]
                        add_node(dep_node)
                        add_edge(target, dep_node)
                    dep_paths.append(path_str)

            all_contexts.append(
                get_context_string_for_llm(target, impact_paths, dep_paths, risk)
            )

        return "\n\n".join(all_contexts), graph_json

    # ------------------------------------------------------------------
    # Answer generation
    # ------------------------------------------------------------------

    def answer_query(self, query: str, depth: int = 5) -> tuple[str, str, dict]:
        """
        Run the full Graph RAG pipeline.

        Returns:
            answer (str)          — LLM-generated answer
            graph_context (str)   — raw graph text injected into the prompt
            pipeline_data (dict)  — {"graph_json": ..., "semantic_nodes": [], "graph_context": ...}
        """
        print(f"[*] Running GRAPH-ONLY retrieval for: '{query}' ...")

        graph_context, graph_json = self.get_graph_context(query, depth=depth)
        pipeline_data = {
            "graph_json": graph_json,
            "semantic_nodes": [],
            "graph_context": graph_context,
        }

        system_prompt = (
            "You are a strict Graph RAG Architecture Assistant.\n"
            "You only have access to STRUCTURAL GRAPH DATA representing the codebase architecture.\n"
            "You do NOT have access to actual source code or logic. You are blind to semantic context.\n\n"
            "Rules:\n"
            "1. Answer strictly based on the provided Call Paths.\n"
            "2. If the user asks *how* a function works internally, politely state that you only have "
            "access to macro-architecture and lack internal logic.\n"
            "3. Always cite the exact call paths provided in the graph data.\n"
            "4. If no graph data was found, say so clearly."
        )

        user_prompt = f"[STRUCTURAL GRAPH DATA]\n{graph_context}\n\n[USER QUESTION]\n{query}"

        print(f"[*] Generating graph-bound response with {self.model} ...")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )

        return response.choices[0].message.content, graph_context, pipeline_data


# =============================================================================
# MAIN — quick test
# =============================================================================

if __name__ == "__main__":
    import sys
    from rich.console import Console
    from rich.markdown import Markdown

    console = Console()

    if len(sys.argv) < 3:
        console.print("[red]Usage: python graph_pipeline.py <ast_json_path> \"your question\"[/]")
        sys.exit(1)

    ast_json = sys.argv[1]
    query = sys.argv[2]

    try:
        pipeline = GraphRAGPipeline(ast_json_path=ast_json)
        answer, graph_ctx, _ = pipeline.answer_query(query)

        console.print("\n[bold cyan]=== GRAPH PIPELINE ANSWER ===[/]\n")
        console.print(Markdown(answer))

        if "No structural graph data" not in graph_ctx:
            console.print("\n[green]✓ Powered by structural graph traversal[/]")
        else:
            console.print("\n[yellow]⚠ No graph data found for this query.[/]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/]")
        sys.exit(1)
