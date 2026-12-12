"""
Hybrid RAG Pipeline
====================

The most powerful of the three pipelines. It fuses:

1. STRUCTURAL GRAPH DATA  — AST parsing → NetworkX graph → impact/dependency traversal
2. SEMANTIC SOURCE CODE   — ChromaDB vector search → relevant code snippets

Together they give the LLM both the architectural truth AND the implementation
details, eliminating the blind spots of each individual approach.

**Best for everything** — both "what breaks?" and "how does it work?" questions.

This file is completely self-contained. It does NOT import from sibling folders.
Everything it needs lives here or in its own requirements.

Usage:
    pipeline = HybridRAGPipeline(ast_json_path="results/flask_ast.json")
    answer, matches, graph_ctx, pipeline_data = pipeline.answer_query(
        "What breaks if I change dispatch_request, and how does it work?"
    )
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import difflib
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import chromadb
import networkx as nx
from dotenv import load_dotenv
from openai import OpenAI

import tree_sitter_python as tspython
from tree_sitter import Language, Parser

try:
    import tree_sitter_javascript as tsjavascript
except ImportError:
    tsjavascript = None


# =============================================================================
# PACKAGE SETUP
# =============================================================================

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent  # project root
load_dotenv(ROOT_DIR / ".env")  # single .env at project root

# Shared OpenAI text-embedding-3-small embedding function lives at the project root.
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from embedding_client import OpenAIEmbeddingFunction


# =============================================================================
# PART 1 — AST PARSER  (tree-sitter based, Python only)
# =============================================================================

@dataclass
class FunctionInfo:
    name: str
    file_path: str
    line: int
    end_line: int
    calls: list[str] = field(default_factory=list)
    decorators: list[str] = field(default_factory=list)


@dataclass
class ClassInfo:
    name: str
    file_path: str
    line: int
    end_line: int
    methods: list[str] = field(default_factory=list)
    bases: list[str] = field(default_factory=list)
    decorators: list[str] = field(default_factory=list)


@dataclass
class ImportInfo:
    module: str
    names: list[str] = field(default_factory=list)
    is_from_import: bool = False
    alias: Optional[str] = None


@dataclass
class FileAnalysis:
    file_path: str
    functions: list[FunctionInfo] = field(default_factory=list)
    classes: list[ClassInfo] = field(default_factory=list)
    imports: list[ImportInfo] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class PythonASTParser:
    def __init__(self):
        self.PY_LANGUAGE = Language(tspython.language())
        self.parser = Parser(self.PY_LANGUAGE)

    def parse_file(self, file_path: str) -> FileAnalysis:
        file_path = str(Path(file_path).resolve())
        analysis = FileAnalysis(file_path=file_path)
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                source_code = f.read()
        except (FileNotFoundError, PermissionError) as e:
            analysis.errors.append(f"Cannot read: {e}")
            return analysis

        tree = self.parser.parse(bytes(source_code, "utf-8"))
        root = tree.root_node
        if root.has_error:
            analysis.errors.append("Syntax errors detected (parsed partially)")

        self._extract_imports(root, analysis)
        self._extract_classes(root, analysis, file_path)
        self._extract_functions(root, analysis, file_path)
        return analysis

    def _extract_imports(self, root, analysis: FileAnalysis):
        for node in self._walk(root):
            if node.type == "import_statement":
                for child in node.children:
                    if child.type == "dotted_name":
                        m = child.text.decode("utf-8")
                        analysis.imports.append(ImportInfo(module=m, names=[m.split(".")[-1]]))
                    elif child.type == "aliased_import":
                        d = child.child_by_field_name("name")
                        a = child.child_by_field_name("alias")
                        if d:
                            m = d.text.decode("utf-8")
                            analysis.imports.append(ImportInfo(
                                module=m, names=[m.split(".")[-1]],
                                alias=a.text.decode("utf-8") if a else None,
                            ))
            elif node.type == "import_from_statement":
                mod_node = node.child_by_field_name("module_name")
                mod = mod_node.text.decode("utf-8") if mod_node else "unknown"
                names = []
                for child in node.children:
                    if child.type == "dotted_name" and child != mod_node:
                        names.append(child.text.decode("utf-8"))
                    elif child.type == "aliased_import":
                        nn = child.child_by_field_name("name")
                        if nn:
                            names.append(nn.text.decode("utf-8"))
                if not names:
                    for child in node.children:
                        if child.type == "wildcard_import":
                            names.append("*")
                analysis.imports.append(ImportInfo(module=mod, names=names, is_from_import=True))

    def _extract_functions(self, root, analysis: FileAnalysis, file_path: str):
        for node in self._walk(root):
            if node.type == "function_definition":
                nn = node.child_by_field_name("name")
                if not nn:
                    continue
                name = nn.text.decode("utf-8")
                decorators = []
                parent = node.parent
                if parent and parent.type == "decorated_definition":
                    for c in parent.children:
                        if c.type == "decorator":
                            dt = c.text.decode("utf-8").lstrip("@")
                            if "(" in dt:
                                dt = dt[:dt.index("(")]
                            decorators.append(dt)
                analysis.functions.append(FunctionInfo(
                    name=name, file_path=file_path,
                    line=node.start_point[0] + 1, end_line=node.end_point[0] + 1,
                    calls=self._extract_calls(node), decorators=decorators,
                ))

    def _extract_classes(self, root, analysis: FileAnalysis, file_path: str):
        for node in self._walk(root):
            if node.type == "class_definition":
                nn = node.child_by_field_name("name")
                if not nn:
                    continue
                name = nn.text.decode("utf-8")
                bases = []
                sc = node.child_by_field_name("superclasses")
                if sc:
                    for arg in sc.children:
                        if arg.type in ("identifier", "attribute"):
                            bases.append(arg.text.decode("utf-8"))
                decorators = []
                parent = node.parent
                if parent and parent.type == "decorated_definition":
                    for c in parent.children:
                        if c.type == "decorator":
                            dt = c.text.decode("utf-8").lstrip("@")
                            if "(" in dt:
                                dt = dt[:dt.index("(")]
                            decorators.append(dt)
                methods = []
                body = node.child_by_field_name("body")
                if body:
                    for child in body.children:
                        t = child
                        if child.type == "decorated_definition":
                            for gc in child.children:
                                if gc.type == "function_definition":
                                    t = gc
                                    break
                        if t.type == "function_definition":
                            mn = t.child_by_field_name("name")
                            if mn:
                                methods.append(mn.text.decode("utf-8"))
                analysis.classes.append(ClassInfo(
                    name=name, file_path=file_path,
                    line=node.start_point[0] + 1, end_line=node.end_point[0] + 1,
                    methods=methods, bases=bases, decorators=decorators,
                ))

    def _extract_calls(self, node) -> list[str]:
        calls = []
        for child in self._walk(node):
            if child.type == "call":
                fn = child.child_by_field_name("function")
                if fn:
                    name = self._call_name(fn)
                    if name:
                        calls.append(name)
        seen: set[str] = set()
        return [c for c in calls if not (c in seen or seen.add(c))]

    def _call_name(self, fn) -> Optional[str]:
        if fn.type == "identifier":
            return fn.text.decode("utf-8")
        if fn.type == "attribute":
            t = fn.text.decode("utf-8")
            return t[5:] if t.startswith("self.") else t
        return None

    def _walk(self, node):
        yield node
        for child in node.children:
            yield from self._walk(child)


class JavaScriptASTParser:
    """
    Parses JavaScript source files (.js, .jsx, .mjs, .cjs) using tree-sitter.
    Extracts function declarations, arrow functions, methods, classes, imports, and calls.
    """

    def __init__(self):
        if tsjavascript is None:
            raise ImportError(
                "tree-sitter-javascript is not installed. Run `pip install tree-sitter-javascript`."
            )
        self.JS_LANGUAGE = Language(tsjavascript.language())
        self.parser = Parser(self.JS_LANGUAGE)

    def parse_file(self, file_path: str) -> FileAnalysis:
        file_path = str(Path(file_path).resolve())
        analysis = FileAnalysis(file_path=file_path)

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                source_code = f.read()
        except (FileNotFoundError, PermissionError) as e:
            analysis.errors.append(f"Could not read file: {e}")
            return analysis

        tree = self.parser.parse(bytes(source_code, "utf-8"))
        root_node = tree.root_node

        if root_node.has_error:
            analysis.errors.append("File contains syntax errors (parsed partially)")

        self._extract_imports(root_node, analysis)
        self._extract_classes(root_node, analysis, file_path)
        self._extract_functions(root_node, analysis, file_path)

        return analysis

    def _extract_imports(self, root_node, analysis: FileAnalysis):
        for node in self._walk_tree(root_node):
            if node.type == "import_statement":
                source_node = node.child_by_field_name("source")
                module_name = ""
                if source_node:
                    module_name = source_node.text.decode("utf-8").strip("'\"`")

                names = []
                for child in node.children:
                    if child.type == "import_clause":
                        for sub in child.children:
                            if sub.type == "identifier":
                                names.append(sub.text.decode("utf-8"))
                            elif sub.type == "named_imports":
                                for spec in sub.children:
                                    if spec.type == "import_specifier":
                                        name_n = spec.child_by_field_name("name")
                                        alias_n = spec.child_by_field_name("alias")
                                        if alias_n:
                                            names.append(alias_n.text.decode("utf-8"))
                                        elif name_n:
                                            names.append(name_n.text.decode("utf-8"))
                            elif sub.type == "namespace_import":
                                for ns_child in sub.children:
                                    if ns_child.type == "identifier":
                                        names.append(ns_child.text.decode("utf-8"))

                if not names and module_name:
                    names = [Path(module_name).stem]

                analysis.imports.append(ImportInfo(
                    module=module_name,
                    names=names,
                    is_from_import=True,
                ))

            elif node.type == "variable_declarator":
                val = node.child_by_field_name("value")
                if val and val.type == "call_expression":
                    fn_node = val.child_by_field_name("function")
                    args_node = val.child_by_field_name("arguments")
                    if fn_node and fn_node.text.decode("utf-8") == "require" and args_node:
                        module_name = ""
                        for arg in args_node.children:
                            if arg.type == "string":
                                module_name = arg.text.decode("utf-8").strip("'\"`")
                                break
                        if module_name:
                            name_node = node.child_by_field_name("name")
                            names = []
                            if name_node:
                                if name_node.type == "identifier":
                                    names.append(name_node.text.decode("utf-8"))
                                elif name_node.type == "object_pattern":
                                    for prop in name_node.children:
                                        if prop.type in ["shorthand_property_identifier_pattern", "identifier"]:
                                            names.append(prop.text.decode("utf-8"))
                                        elif prop.type == "pair_pattern":
                                            val_n = prop.child_by_field_name("value")
                                            if val_n:
                                                names.append(val_n.text.decode("utf-8"))

                            analysis.imports.append(ImportInfo(
                                module=module_name,
                                names=names if names else [Path(module_name).stem],
                                is_from_import=False,
                            ))

    def _extract_classes(self, root_node, analysis: FileAnalysis, file_path: str):
        for node in self._walk_tree(root_node):
            if node.type == "class_declaration":
                name_node = node.child_by_field_name("name")
                if not name_node:
                    continue
                class_name = name_node.text.decode("utf-8")

                bases = []
                for child in node.children:
                    if child.type == "class_heritage":
                        for sub in child.children:
                            if sub.type in ["identifier", "member_expression"]:
                                bases.append(sub.text.decode("utf-8"))

                methods = []
                body_node = node.child_by_field_name("body")
                if body_node:
                    for child in body_node.children:
                        if child.type == "method_definition":
                            m_name_node = child.child_by_field_name("name")
                            if m_name_node:
                                methods.append(m_name_node.text.decode("utf-8"))

                analysis.classes.append(ClassInfo(
                    name=class_name,
                    file_path=file_path,
                    line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    methods=methods,
                    bases=bases,
                ))

    def _extract_functions(self, root_node, analysis: FileAnalysis, file_path: str):
        for node in self._walk_tree(root_node):
            if node.type == "function_declaration":
                name_node = node.child_by_field_name("name")
                if name_node:
                    func_name = name_node.text.decode("utf-8")
                    calls = self._extract_calls_from_node(node)
                    analysis.functions.append(FunctionInfo(
                        name=func_name,
                        file_path=file_path,
                        line=node.start_point[0] + 1,
                        end_line=node.end_point[0] + 1,
                        calls=calls,
                    ))

            elif node.type == "variable_declarator":
                name_node = node.child_by_field_name("name")
                val_node = node.child_by_field_name("value")
                if name_node and val_node and val_node.type in ["arrow_function", "function_expression", "function"]:
                    if name_node.type == "identifier":
                        func_name = name_node.text.decode("utf-8")
                        calls = self._extract_calls_from_node(val_node)
                        analysis.functions.append(FunctionInfo(
                            name=func_name,
                            file_path=file_path,
                            line=node.start_point[0] + 1,
                            end_line=node.end_point[0] + 1,
                            calls=calls,
                        ))

            elif node.type == "method_definition":
                name_node = node.child_by_field_name("name")
                body_node = node.child_by_field_name("body")
                if name_node:
                    func_name = name_node.text.decode("utf-8")
                    calls = self._extract_calls_from_node(body_node or node)
                    analysis.functions.append(FunctionInfo(
                        name=func_name,
                        file_path=file_path,
                        line=node.start_point[0] + 1,
                        end_line=node.end_point[0] + 1,
                        calls=calls,
                    ))

    def _extract_calls_from_node(self, node) -> list[str]:
        calls = []
        for child in self._walk_tree(node):
            if child.type == "call_expression":
                fn_node = child.child_by_field_name("function")
                if fn_node:
                    call_name = self._get_call_name(fn_node)
                    if call_name:
                        calls.append(call_name)
        seen = set()
        return [c for c in calls if not (c in seen or seen.add(c))]

    def _get_call_name(self, fn_node) -> Optional[str]:
        if fn_node.type == "identifier":
            return fn_node.text.decode("utf-8")
        elif fn_node.type == "member_expression":
            prop = fn_node.child_by_field_name("property")
            obj = fn_node.child_by_field_name("object")
            if prop:
                prop_text = prop.text.decode("utf-8")
                if obj and obj.text.decode("utf-8") == "this":
                    return prop_text
                if obj:
                    return f"{obj.text.decode('utf-8')}.{prop_text}"
                return prop_text
        return None

    def _walk_tree(self, node):
        yield node
        for child in node.children:
            yield from self._walk_tree(child)


class CodebaseASTParser:
    """
    Unified AST Parser supporting Python (.py) and JavaScript (.js, .jsx, .mjs, .cjs).
    """

    PYTHON_EXTENSIONS = {".py"}
    JAVASCRIPT_EXTENSIONS = {".js", ".jsx", ".mjs", ".cjs"}

    def __init__(self):
        self.py_parser = PythonASTParser()
        self.js_parser = None
        if tsjavascript is not None:
            try:
                self.js_parser = JavaScriptASTParser()
            except Exception as e:
                print(f"[Warning] Failed to initialize JavaScriptASTParser: {e}")

    def parse_file(self, file_path: str) -> FileAnalysis:
        ext = Path(file_path).suffix.lower()
        if ext in self.PYTHON_EXTENSIONS:
            return self.py_parser.parse_file(file_path)
        elif ext in self.JAVASCRIPT_EXTENSIONS:
            if self.js_parser is not None:
                return self.js_parser.parse_file(file_path)
            else:
                analysis = FileAnalysis(file_path=str(Path(file_path).resolve()))
                analysis.errors.append("JavaScript parser not available. Install tree-sitter-javascript.")
                return analysis
        else:
            analysis = FileAnalysis(file_path=str(Path(file_path).resolve()))
            analysis.errors.append(f"Unsupported file extension: {ext}")
            return analysis


class RepoParser:
    EXCLUDE = ["tests", "test", "venv", ".venv", "__pycache__",
               ".git", "node_modules", ".tox", "docs", "examples", "dist", "build"]
    SUPPORTED_EXTENSIONS = {".py", ".js", ".jsx", ".mjs", ".cjs"}

    def __init__(self):
        self.parser = CodebaseASTParser()

    def parse_repo(self, repo_path: str, exclude_dirs: list[str] = None, progress_cb=None) -> list[FileAnalysis]:
        exclude = exclude_dirs or self.EXCLUDE
        repo = Path(repo_path).resolve()
        source_files = []
        for root, dirs, files in os.walk(repo):
            dirs[:] = [d for d in dirs if d not in exclude]
            for f in files:
                if Path(f).suffix.lower() in self.SUPPORTED_EXTENSIONS:
                    source_files.append(os.path.join(root, f))
        print(f"Found {len(source_files)} supported source files in {repo}")
        total = len(source_files)
        results: list[FileAnalysis] = []
        for i, file_path in enumerate(source_files, 1):
            results.append(self.parser.parse_file(file_path))
            if progress_cb:
                progress_cb(f"Parsing source files with tree-sitter ({i}/{total})")
        return results


# =============================================================================
# PART 2 — DEPENDENCY GRAPH  (NetworkX)
# =============================================================================

class DependencyGraph:
    def __init__(self):
        self.graph = nx.DiGraph()
        self.resolution_map: dict[str, dict[str, str]] = {}

    def build_from_analysis(self, analyses: list[dict]):
        for fd in analyses:
            fp = fd["file_path"]
            rp = self._rel(fp)
            self.graph.add_node(rp, type="file", path=fp)
            self._process_imports(fp, fd.get("imports", []))
            for cls in fd.get("classes", []):
                fq_cls = f"{rp}:{cls['name']}"
                self.graph.add_node(fq_cls, type="class", name=cls["name"], file=rp)
                self.graph.add_edge(rp, fq_cls, relation="contains")
                for meth in cls.get("methods", []):
                    fq_m = f"{fq_cls}.{meth}"
                    self.graph.add_node(fq_m, type="function", name=meth, file=rp, class_name=cls["name"])
                    self.graph.add_edge(fq_cls, fq_m, relation="contains")
            for func in fd.get("functions", []):
                fq = f"{rp}:{func['name']}"
                if fq not in self.graph:
                    self.graph.add_node(fq, type="function", name=func["name"], file=rp)
                    self.graph.add_edge(rp, fq, relation="contains")

        for fd in analyses:
            rp = self._rel(fd["file_path"])
            for func in fd.get("functions", []):
                caller = self._find(rp, func["name"])
                if not caller:
                    continue
                for callee_raw in func.get("calls", []):
                    callee = self._resolve(rp, callee_raw)
                    if callee:
                        self.graph.add_edge(caller, callee, relation="calls")

        for fd in analyses:
            rp = self._rel(fd["file_path"])
            for cls in fd.get("classes", []):
                fq_cls = f"{rp}:{cls['name']}"
                for base in cls.get("bases", []):
                    base_node = self._resolve(rp, base)
                    if base_node:
                        self.graph.add_edge(fq_cls, base_node, relation="inherits")

    def _rel(self, abs_path: str) -> str:
        p = Path(abs_path)
        for anchor in ("repos", "repositories"):
            if anchor in p.parts:
                idx = p.parts.index(anchor)
                return "/".join(p.parts[idx + 2:])
        # Fallback: last 3 segments to avoid collisions between same-named files
        # in different directories (e.g. two files both named "utils.py").
        return "/".join(p.parts[-3:]) if len(p.parts) >= 3 else p.name

    def _process_imports(self, file_path: str, imports: list[dict]):
        rp = self._rel(file_path)
        self.resolution_map.setdefault(rp, {})
        for imp in imports:
            for name in imp.get("names", []):
                self.resolution_map[rp][name] = f"{imp['module']}.{name}"

    def _find(self, rel_path: str, name: str) -> Optional[str]:
        for node, data in self.graph.nodes(data=True):
            if data.get("file") == rel_path and data.get("name") == name:
                return node
        return None

    def _resolve(self, caller_file: str, callee_raw: str) -> Optional[str]:
        local = self._find(caller_file, callee_raw)
        if local:
            return local
        for name in self.resolution_map.get(caller_file, {}):
            if callee_raw == name or callee_raw.startswith(name + "."):
                for node, data in self.graph.nodes(data=True):
                    if data.get("name") == name:
                        return node
        return None

    def get_impact_radius(self, node_name: str, depth: int = 5) -> list[str]:
        if node_name not in self.graph:
            return []
        inv = self.graph.reverse()
        affected = []
        for d in range(1, depth + 1):
            affected.extend(nx.descendants_at_distance(inv, node_name, distance=d))
        return list(set(affected))

    def get_dependencies(self, node_name: str, depth: int = 5) -> list[str]:
        if node_name not in self.graph:
            return []
        deps = []
        for d in range(1, depth + 1):
            deps.extend(nx.descendants_at_distance(self.graph, node_name, distance=d))
        return list(set(deps))


def _load_graph(ast_json_path: str) -> DependencyGraph:
    with open(ast_json_path, "r") as f:
        data = json.load(f)
    g = DependencyGraph()
    g.build_from_analysis(data)
    return g


# =============================================================================
# PART 3 — VECTOR INDEX  (ChromaDB + local embeddings, AST-chunked)
# =============================================================================

class VectorIndex:
    """
    Stores AST-chunked code in ChromaDB using OpenAI text-embedding-3-small
    embeddings (API key + base URL from the shared root `.env`).
    """

    def __init__(self, collection_name: str, **_kwargs):
        self._ef = OpenAIEmbeddingFunction()
        self.embedding_model = self._ef.model

        chroma = chromadb.PersistentClient(path=str(ROOT_DIR / "chroma_data"))
        self.collection = chroma.get_or_create_collection(
            name=collection_name,
            embedding_function=self._ef,
        )

    def add_chunks(self, chunks: list[dict], force: bool = False, progress_cb=None):
        if not force and self.collection.count() > 0:
            print(f"  Collection '{self.collection.name}' already has "
                  f"{self.collection.count()} items — skipping (use --force to re-index).")
            return
        total = len(chunks)
        for offset in range(0, total, 50):
            batch = chunks[offset : offset + 50]
            # ChromaDB calls the embedding function automatically when ef is set
            self.collection.upsert(
                ids=[c["id"] for c in batch],
                documents=[c["content"] for c in batch],
                metadatas=[c["metadata"] for c in batch],
            )
            if progress_cb:
                done = min(offset + 50, total)
                progress_cb(
                    f"Embedding chunks with {self.embedding_model} ({done}/{total})"
                )
        print(f"  Indexed {total} chunks into '{self.collection.name}'")

    def search(self, query: str, n_results: int = 5) -> list[dict]:
        if self.collection.count() == 0:
            return []
        results = self.collection.query(
            query_texts=[query],
            n_results=min(n_results, self.collection.count()),
        )
        docs   = results["documents"][0]
        metas  = results["metadatas"][0]
        dists  = results.get("distances", [[]])[0]
        return [
            {"content": d, "metadata": m, "distance": dist}
            for d, m, dist in zip(docs, metas, dists)
        ]


class CodeChunker:
    """Extracts function/class bodies from AST JSON for vector indexing."""

    def __init__(self, ast_json_path: str, root_dir: Path):
        with open(ast_json_path, "r") as f:
            self.analysis = json.load(f)
        self.root_dir = root_dir

    def extract_chunks(self) -> list[dict]:
        chunks = []
        for file_data in self.analysis:
            fp = file_data["file_path"]
            if not Path(fp).exists():
                continue
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    lines = f.readlines()
            except Exception:
                continue

            try:
                rel = os.path.relpath(fp, self.root_dir)
            except ValueError:
                rel = Path(fp).name

            for func in file_data.get("functions", []):
                body = "".join(lines[func["line"] - 1: func["end_line"]])
                cid = f"{rel}:func:{func['name']}:{func['line']}"
                chunks.append({
                    "id": cid, "content": body,
                    "metadata": {
                        "type": "function", "name": func["name"],
                        "file": rel, "line": func["line"], "end_line": func["end_line"],
                    },
                })

            for cls in file_data.get("classes", []):
                body = "".join(lines[cls["line"] - 1: cls["end_line"]])
                cid = f"{rel}:class:{cls['name']}:{cls['line']}"
                chunks.append({
                    "id": cid, "content": body,
                    "metadata": {
                        "type": "class", "name": cls["name"],
                        "file": rel, "line": cls["line"], "end_line": cls["end_line"],
                    },
                })

        return chunks


# =============================================================================
# PART 4 — QUERY ROUTER  (LLM intent extraction)
# =============================================================================

class LLMQueryRouter:
    def __init__(self, client: OpenAI, model: str = None):
        self.client = client
        self.model = model or os.getenv("CHAT_MODEL", "gpt-4o-mini")

    def extract_intent(self, query: str) -> dict:
        system_prompt = (
            "You are a routing agent for a codebase graph RAG system.\n"
            "Given a human query, extract the specific literal function or class names they are asking about.\n"
            "Also determine the strict 'direction' of graph traversal:\n"
            "- 'backward'  (impact: what breaks, what calls X, what is affected)\n"
            "- 'forward'   (dependencies: what does X call, what does X depend on)\n"
            "- 'both'      (ambiguous or general)\n"
            "Return ONLY a raw valid JSON object.\n"
            'Example: {"target_nodes": ["authenticate_user"], "direction": "backward"}'
        )
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
                response_format={"type": "json_object"},
                temperature=0, max_tokens=60,
            )
            return json.loads(resp.choices[0].message.content)
        except Exception as e:
            print(f"[dim]Router warning: {e}. Using heuristics.[/dim]")
            return {"target_nodes": [], "direction": "none"}


# =============================================================================
# PART 5 — GRAPH SEARCH HELPERS
# =============================================================================

def _extract_target_node(query: str, builder: DependencyGraph, router_words: list = None) -> list[str]:
    name_to_nodes: dict[str, list[str]] = {}
    for node, data in builder.graph.nodes(data=True):
        name = data.get("name")
        if name:
            name_to_nodes.setdefault(name, []).append(node)

    available = list(name_to_nodes.keys())
    found: set[str] = set()

    def search(words: list[str]):
        for word in words:
            w = word.lower()
            if w in name_to_nodes:
                found.update(name_to_nodes[w])
            else:
                for m in difflib.get_close_matches(w, available, n=2, cutoff=0.85):
                    found.update(name_to_nodes[m])
                for name in available:
                    if len(w) > 3 and w in name.lower():
                        found.update(name_to_nodes[name])

    if router_words:
        search(router_words)
    if not found:
        search(re.findall(r'\b[a-zA-Z_]\w{3,}\b', query))

    return list(found)


def _search_direction(query: str, router_dir: str = "none") -> str:
    if router_dir in ("backward", "forward", "both"):
        return router_dir
    q = query.lower()
    if re.search(r'calls?\s+\w+', q) and not re.search(r'does\s+\w+\s+call', q):
        return "backward"
    if any(w in q for w in ["affect", "change", "impact", "modify", "break", "calls"]):
        return "backward"
    if any(w in q for w in ["depend", "use", "call", "inside"]):
        return "forward"
    return "both"


def _context_string(node: str, impact: list[str], deps: list[str], risk: str) -> str:
    ctx = f"STRUCTURAL GRAPH DATA FOR: {node}\nArchitectural Risk Level: {risk}\n"
    if impact:
        ctx += "Components that CALL this (impact if changed):\n"
        for p in impact:
            ctx += f"  - {p}\n"
    if deps:
        ctx += "This function DEPENDS ON:\n"
        for p in deps:
            ctx += f"  - {p}\n"
    return ctx


# =============================================================================
# HYBRID RAG PIPELINE
# =============================================================================

class HybridRAGPipeline:
    """
    Fuses structural graph data + semantic vector search for comprehensive
    codebase Q&A.

    Args:
        ast_json_path: Path to the AST JSON file produced by RepoParser.
        model: OpenAI (or OpenRouter) chat model name.
    """

    def __init__(self, ast_json_path: str, model: str = "gpt-4o-mini"):
        api_key = os.getenv("OPENAI_API_KEY")

        # We allow running without an API key for the index command (AST parsing
        # is fully local). The key is only required when calling answer_query().
        is_openrouter = bool(api_key and api_key.startswith("sk-or-"))
        base_url = os.getenv("OPENAI_BASE_URL")
        if not base_url and is_openrouter:
            base_url = "https://openrouter.ai/api/v1"

        client_opts: dict = {"api_key": api_key or "no-key-set"}
        if base_url:
            client_opts["base_url"] = base_url

        self.openai_client = OpenAI(**client_opts)
        self._has_api_key = bool(api_key)

        default_model = "openai/gpt-4o-mini" if is_openrouter else "gpt-4o-mini"
        self.model = os.getenv("CHAT_MODEL", default_model if model == "gpt-4o-mini" else model)

        default_emb = "openai/text-embedding-3-small" if is_openrouter else "text-embedding-3-small"
        self.embedding_model = os.getenv("EMBEDDING_MODEL", default_emb)

        self.ast_json_path = str(Path(ast_json_path).resolve())

        # Load graph lazily — the AST JSON might not exist yet (first-time index).
        if Path(self.ast_json_path).exists():
            print(f"[*] Loading dependency graph from {self.ast_json_path} ...")
            self.graph_builder = _load_graph(self.ast_json_path)
        else:
            print(f"[*] AST JSON not found yet — graph will be loaded after index_repository().")
            self.graph_builder = None

        # Set up vector index using local embeddings
        collection_name = self._collection_name(self.ast_json_path)
        self.vector_index = VectorIndex(collection_name=collection_name)

        self.router = LLMQueryRouter(client=self.openai_client, model=self.model)

    @staticmethod
    def _collection_name(ast_json_path: str) -> str:
        """Derive a stable, Chroma-compatible collection name from the AST JSON path."""
        p = Path(ast_json_path)
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", p.stem).strip("-_").lower()
        slug = (slug or "codebase")[:40]
        suffix = hashlib.sha256(str(p.resolve()).encode()).hexdigest()[:12]
        return f"hybrid-{slug}-{suffix}"

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_repository(self, repo_path: str, force: bool = False) -> int:
        """
        Parse the repository and build/refresh both the AST JSON and the
        ChromaDB vector index.

        AST parsing is fully local (no API key needed).
        Vector indexing requires OPENAI_API_KEY.

        Args:
            repo_path: Path to the repository to index.
            force: If True, re-index even if the collection already has data.
            progress_cb: Optional callable(str) invoked with human-readable
                progress steps as indexing proceeds.

        Returns:
            Number of chunks indexed.
        """
        repo = Path(repo_path).resolve()

        def step(msg: str):
            print(msg)
            if progress_cb:
                progress_cb(msg)

        # 1. AST parsing (always runs, no API key needed)
        step(f"[*] Parsing Python/JS files in {repo} ...")
        rp = RepoParser()
        results = rp.parse_repo(str(repo), progress_cb=progress_cb)
        total_funcs = sum(len(r.functions) for r in results)
        step(f"    {len(results)} files, {total_funcs} functions")

        out_path = Path(self.ast_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump([asdict(r) for r in results], f, indent=2)
        step(f"    AST saved to {out_path}")

        # Reload graph with fresh data
        step("Building dependency graph (NetworkX) ...")
        self.graph_builder = _load_graph(self.ast_json_path)
        step(f"    Graph built — {self.graph_builder.graph.number_of_nodes()} nodes, "
             f"{self.graph_builder.graph.number_of_edges()} edges")

        # 2. Vector indexing (requires API key)
        if not self._has_api_key:
            step("    ⚠  OPENAI_API_KEY not set — skipping vector indexing.")
            step("       Set the key in .env, then re-run with --force to build the vector index.")
            return 0

        step("[*] Extracting code chunks for vector indexing ...")
        chunker = CodeChunker(self.ast_json_path, root_dir=repo)
        chunks = chunker.extract_chunks()
        step(f"    {len(chunks)} chunks extracted")

        self.vector_index.add_chunks(chunks, force=force, progress_cb=progress_cb)
        step(f"    Index complete — {len(chunks)} chunks stored with {self.vector_index.embedding_model}.")
        return len(chunks)

    # ------------------------------------------------------------------
    # Graph context
    # ------------------------------------------------------------------

    def get_graph_context(self, query: str, depth: int = 5) -> tuple[str, dict]:
        if self.graph_builder is None:
            return "No structural graph data available. Run index_repository() first.", {"nodes": [], "edges": []}
        intent = self.router.extract_intent(query)
        targets = _extract_target_node(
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

        if not targets:
            return "No structural graph data found for this query.", graph_json

        direction = _search_direction(query, router_dir=intent.get("direction", "none"))
        contexts: list[str] = []

        for target in targets:
            add_node(target)
            in_deg = self.graph_builder.graph.in_degree(target)
            risk = "HIGH" if in_deg > 5 else ("MEDIUM" if in_deg > 2 else "LOW")

            impact_paths: list[str] = []
            dep_paths: list[str] = []

            if direction in ("backward", "both"):
                for imp in self.graph_builder.get_impact_radius(target, depth=depth):
                    if self.graph_builder.graph.nodes[imp].get("type") == "file":
                        continue
                    try:
                        path = nx.shortest_path(self.graph_builder.graph, source=imp, target=target)
                        ps = " -> ".join(p.split(":")[-1] for p in path)
                        for i in range(len(path) - 1):
                            add_node(path[i]); add_node(path[i + 1]); add_edge(path[i], path[i + 1])
                    except Exception:
                        ps = imp.split(":")[-1]
                        add_node(imp); add_edge(imp, target)
                    impact_paths.append(ps)

            if direction in ("forward", "both"):
                for dep in self.graph_builder.get_dependencies(target, depth=depth):
                    if self.graph_builder.graph.nodes[dep].get("type") == "file":
                        continue
                    try:
                        path = nx.shortest_path(self.graph_builder.graph, source=target, target=dep)
                        ps = " -> ".join(p.split(":")[-1] for p in path)
                        for i in range(len(path) - 1):
                            add_node(path[i]); add_node(path[i + 1]); add_edge(path[i], path[i + 1])
                    except Exception:
                        ps = dep.split(":")[-1]
                        add_node(dep); add_edge(target, dep)
                    dep_paths.append(ps)

            contexts.append(_context_string(target, impact_paths, dep_paths, risk))

        return "\n\n".join(contexts), graph_json

    # ------------------------------------------------------------------
    # Semantic search
    # ------------------------------------------------------------------

    def search_semantic(self, query: str, n_results: int = 5) -> list[dict]:
        return self.vector_index.search(query, n_results=n_results)

    # ------------------------------------------------------------------
    # Hybrid answer generation
    # ------------------------------------------------------------------

    def answer_query(
        self, query: str, n_results: int = 5, depth: int = 5
    ) -> tuple[str, list[dict], str, dict]:
        """
        Run the full Hybrid RAG pipeline.

        Returns:
            answer (str)             — LLM answer
            semantic_matches (list)  — vector search results
            graph_context (str)      — raw graph text
            pipeline_data (dict)     — {"graph_json", "semantic_nodes", "graph_context"}
        """
        if not self._has_api_key:
            raise ValueError(
                "OPENAI_API_KEY not set. Add it to .env then restart.\n"
                f"  echo OPENAI_API_KEY=sk-... >> \"{PACKAGE_DIR / '.env'}\""
            )
        print(f"[*] Running HYBRID retrieval for: '{query}' ...")

        # 1. Graph traversal
        print("    ↳ Traversing dependency graph ...")
        graph_context, graph_json = self.get_graph_context(query, depth=depth)

        # 2. Semantic vector search
        print("    ↳ Querying ChromaDB vector index ...")
        semantic_matches = self.search_semantic(query, n_results=n_results)

        vector_chunks: list[str] = []
        semantic_nodes: list[dict] = []
        for match in semantic_matches:
            meta = match["metadata"]
            vector_chunks.append(
                f"--- Source: {meta['file']} (Line {meta.get('line', '?')}) ---\n{match['content']}"
            )
            semantic_nodes.append({
                "file": meta["file"],
                "line": meta.get("line", "?"),
                "content": match["content"],
            })

        vector_str = "\n\n".join(vector_chunks) if vector_chunks else "(No semantic results found)"

        pipeline_data = {
            "graph_json": graph_json,
            "semantic_nodes": semantic_nodes,
            "graph_context": graph_context,
        }

        # 3. Fused prompt
        system_prompt = (
            "You are an advanced Hybrid RAG AI for Codebase Comprehension.\n"
            "You have access to two distinct forms of data:\n"
            "1. STRUCTURAL GRAPH DATA: Mathematically proven architecture. What calls what. "
            "This is undeniable truth — do not contradict it.\n"
            "2. SEMANTIC SOURCE CODE: Text chunks from the actual source files, retrieved by vector similarity.\n\n"
            "Your Rules:\n"
            "- If asked 'What breaks if I change X?', prioritize STRUCTURAL GRAPH DATA for exact impact. "
            "Quote the exact Call Paths provided.\n"
            "- Use SEMANTIC SOURCE CODE to explain *how* things work inside functions.\n"
            "- Warn immediately if a changed item has HIGH Architectural Risk.\n"
            "- Always cite File Names and exact Call Paths from the graph data.\n"
            "- Do NOT hallucinate dependencies not present in STRUCTURAL GRAPH DATA. "
            "The graph is the authority on architecture.\n"
            "- Provide a professional, complete answer to the user's question."
        )

        user_prompt = f"""\
=============================
[1] STRUCTURAL GRAPH DATA
=============================
{graph_context}

=============================
[2] SEMANTIC SOURCE CODE
=============================
{vector_str}

=============================
USER QUESTION
=============================
{query}"""

        print(f"[*] Fusing contexts and generating response with {self.model} ...")
        response = self.openai_client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )

        return response.choices[0].message.content, semantic_matches, graph_context, pipeline_data


# =============================================================================
# MAIN — quick test
# =============================================================================

if __name__ == "__main__":
    import sys
    from rich.console import Console
    from rich.markdown import Markdown

    console = Console()

    if len(sys.argv) < 3:
        console.print("[red]Usage: python hybrid_pipeline.py <ast_json_path> \"your question\"[/]")
        sys.exit(1)

    ast_json = sys.argv[1]
    query = sys.argv[2]

    try:
        pipeline = HybridRAGPipeline(ast_json_path=ast_json)
        answer, matches, graph_ctx, _ = pipeline.answer_query(query)

        console.print("\n[bold green]=== HYBRID ANSWER ===[/]\n")
        console.print(Markdown(answer))

        console.print("\n[bold yellow]Semantic sources:[/]")
        for m in matches:
            meta = m["metadata"]
            console.print(f"  - {meta['file']} (L{meta.get('line', '?')})")

        if "No structural graph data" not in graph_ctx:
            console.print("[green]✓ Structural call paths included[/]")
        else:
            console.print("[yellow]⚠ No graph nodes matched — fell back to pure semantic.[/]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/]")
        sys.exit(1)
