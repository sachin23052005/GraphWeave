"""
Dependency Graph Builder using NetworkX.
=========================================

Takes the JSON output from ast_parser.py and builds a directed graph
representing the codebase architecture.

NODES:
  - Files    (type='file')
  - Classes  (type='class')
  - Functions / Methods (type='function')

EDGES:
  - 'contains'  (File → Class, Class → Method, File → Function)
  - 'calls'     (Function A → Function B)
  - 'inherits'  (Class A → Class B)

Usage:
    from graph_builder import DependencyGraph, load_graph

    builder = load_graph("results/flask_ast.json")
    print(builder.graph.number_of_nodes())
    print(builder.get_impact_radius("dispatch_request"))
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Optional

import networkx as nx


class DependencyGraph:
    """
    NetworkX-backed directed dependency graph for a Python codebase.
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        # Maps { relative_file_path: { local_name: fully_qualified_name } }
        self.resolution_map: Dict[str, Dict[str, str]] = {}

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build_from_analysis(self, analyses: List[Dict[str, Any]]):
        """
        Build the graph from a list of FileAnalysis dicts (the JSON output
        of RepoParser / ast_parser.py).
        """
        # Pass 1 — nodes
        for file_data in analyses:
            file_path = file_data["file_path"]
            rel_path = self._get_repo_rel_path(file_path)

            # File node
            self.graph.add_node(rel_path, type="file", path=file_path)

            # Build import resolution table for this file
            self._process_imports(file_path, file_data.get("imports", []))

            # Class nodes + method nodes
            for cls in file_data.get("classes", []):
                cls_name = cls["name"]
                fq_cls = f"{rel_path}:{cls_name}"
                self.graph.add_node(fq_cls, type="class", name=cls_name, file=rel_path)
                self.graph.add_edge(rel_path, fq_cls, relation="contains")

                for meth_name in cls.get("methods", []):
                    fq_meth = f"{fq_cls}.{meth_name}"
                    self.graph.add_node(
                        fq_meth, type="function", name=meth_name,
                        file=rel_path, class_name=cls_name,
                    )
                    self.graph.add_edge(fq_cls, fq_meth, relation="contains")

            # Standalone function nodes
            for func in file_data.get("functions", []):
                func_name = func["name"]
                fq_func = f"{rel_path}:{func_name}"
                if fq_func not in self.graph:
                    self.graph.add_node(fq_func, type="function", name=func_name, file=rel_path)
                    self.graph.add_edge(rel_path, fq_func, relation="contains")

        # Pass 2 — call edges
        for file_data in analyses:
            rel_path = self._get_repo_rel_path(file_data["file_path"])
            for func in file_data.get("functions", []):
                caller_node = self._find_node_in_file(rel_path, func["name"])
                if not caller_node:
                    continue
                for callee_raw in func.get("calls", []):
                    callee_node = self._resolve_call(rel_path, callee_raw)
                    if callee_node:
                        self.graph.add_edge(caller_node, callee_node, relation="calls")

        # Pass 3 — inheritance edges
        for file_data in analyses:
            rel_path = self._get_repo_rel_path(file_data["file_path"])
            for cls in file_data.get("classes", []):
                fq_cls = f"{rel_path}:{cls['name']}"
                for base in cls.get("bases", []):
                    base_node = self._resolve_call(rel_path, base)
                    if base_node:
                        self.graph.add_edge(fq_cls, base_node, relation="inherits")

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------

    def _get_repo_rel_path(self, abs_path: str) -> str:
        """
        Convert an absolute path to a short relative path suitable for node IDs.
        Looks for 'repos' or 'repositories' in the path as an anchor.
        Falls back to the last 3 path segments to avoid filename collisions.
        """
        p = Path(abs_path)
        parts = p.parts
        for anchor in ("repos", "repositories"):
            if anchor in parts:
                idx = parts.index(anchor)
                # repos/<name>/rest/of/path  → skip repos/<name>
                return "/".join(parts[idx + 2:])
        # Fallback: use last 3 segments (dir/subdir/file.py) to avoid collisions
        # when two files in different directories share the same basename.
        return "/".join(parts[-3:]) if len(parts) >= 3 else p.name

    # ------------------------------------------------------------------
    # Import resolution
    # ------------------------------------------------------------------

    def _process_imports(self, file_path: str, imports: List[Dict[str, Any]]):
        rel_path = self._get_repo_rel_path(file_path)
        self.resolution_map.setdefault(rel_path, {})
        for imp in imports:
            module = imp["module"]
            for name in imp.get("names", []):
                self.resolution_map[rel_path][name] = f"{module}.{name}"

    # ------------------------------------------------------------------
    # Node lookup
    # ------------------------------------------------------------------

    def _find_node_in_file(self, rel_path: str, name: str) -> Optional[str]:
        """Return the fully-qualified node ID for a function/class in this file."""
        for node, data in self.graph.nodes(data=True):
            if data.get("file") == rel_path and data.get("name") == name:
                return node
        return None

    def _resolve_call(self, caller_file: str, callee_raw: str) -> Optional[str]:
        """
        Try to resolve a raw call name to a graph node.
        1. Local search (same file)
        2. Import-based search
        """
        # 1. Local
        local = self._find_node_in_file(caller_file, callee_raw)
        if local:
            return local

        # 2. Import-based
        for name, fq_name in self.resolution_map.get(caller_file, {}).items():
            if callee_raw == name or callee_raw.startswith(name + "."):
                for node, data in self.graph.nodes(data=True):
                    if data.get("name") == name:
                        return node
        return None

    # ------------------------------------------------------------------
    # Graph queries
    # ------------------------------------------------------------------

    def get_impact_radius(self, node_name: str, depth: int = 5) -> List[str]:
        """
        Who calls/depends on this node? (backward traversal)
        Returns all nodes that have a path TO node_name in the graph.
        """
        if node_name not in self.graph:
            return []
        inverted = self.graph.reverse()
        affected = []
        for d in range(1, depth + 1):
            affected.extend(nx.descendants_at_distance(inverted, node_name, distance=d))
        return list(set(affected))

    def get_dependencies(self, node_name: str, depth: int = 5) -> List[str]:
        """
        What does this node call/depend on? (forward traversal)
        Returns all nodes reachable FROM node_name in the graph.
        """
        if node_name not in self.graph:
            return []
        deps = []
        for d in range(1, depth + 1):
            deps.extend(nx.descendants_at_distance(self.graph, node_name, distance=d))
        return list(set(deps))

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def save_graph(self, path: str):
        nx.write_graphml(self.graph, path)
        print(f"Graph saved to {path}")


# =============================================================================
# HELPER: load graph from AST JSON
# =============================================================================

def load_graph(ast_json_path: str) -> DependencyGraph:
    """
    Load AST JSON produced by RepoParser and return a built DependencyGraph.
    """
    ast_json_path = str(Path(ast_json_path).resolve())
    if not Path(ast_json_path).exists():
        raise FileNotFoundError(
            f"AST JSON not found: {ast_json_path}\n"
            "Run:  python cli.py index <repo_path>  to generate it first."
        )
    with open(ast_json_path, "r") as f:
        data = json.load(f)
    builder = DependencyGraph()
    builder.build_from_analysis(data)
    return builder


# =============================================================================
# MAIN — quick test
# =============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python graph_builder.py <ast_json_path>")
        sys.exit(1)

    builder = load_graph(sys.argv[1])
    print(f"Nodes: {builder.graph.number_of_nodes()}")
    print(f"Edges: {builder.graph.number_of_edges()}")

    # Top 10 by in-degree (most-called nodes)
    in_degrees = sorted(builder.graph.in_degree(), key=lambda x: x[1], reverse=True)
    print("\nTop 10 most-called nodes:")
    for node, deg in in_degrees[:10]:
        node_type = builder.graph.nodes[node].get("type", "?")
        print(f"  [{node_type}] {node}  ← {deg} callers")
