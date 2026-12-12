"""
AST Parser for Python and JavaScript source files using tree-sitter.
=====================================================================

Extracts structural information from codebases:
  - Supported Languages: Python (.py) & JavaScript (.js, .jsx, .mjs, .cjs)
  - Function definitions (name, file, line numbers, body, decorators/modifiers)
  - Class definitions (name, bases/extends, methods)
  - Import statements (ES6 import, CommonJS require, Python import)
  - Function-to-function call edges (caller → callee)

The output JSON is consumed by graph_builder.py to construct the dependency graph.

Usage (standalone):
    python ast_parser.py path/to/repo        # parse whole repo → saves JSON
    python ast_parser.py path/to/file.js     # parse single file → prints table
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

from tree_sitter import Language, Parser
import tree_sitter_python as tspython

try:
    import tree_sitter_javascript as tsjavascript
except ImportError:
    tsjavascript = None


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class FunctionInfo:
    """A function found in source code."""
    name: str
    file_path: str
    line: int
    end_line: int
    calls: list[str] = field(default_factory=list)
    decorators: list[str] = field(default_factory=list)


@dataclass
class ClassInfo:
    """A class definition found in source code."""
    name: str
    file_path: str
    line: int
    end_line: int
    methods: list[str] = field(default_factory=list)
    bases: list[str] = field(default_factory=list)
    decorators: list[str] = field(default_factory=list)


@dataclass
class ImportInfo:
    """An import statement."""
    module: str
    names: list[str] = field(default_factory=list)
    is_from_import: bool = False
    alias: Optional[str] = None


@dataclass
class FileAnalysis:
    """Complete analysis of a single source file."""
    file_path: str
    functions: list[FunctionInfo] = field(default_factory=list)
    classes: list[ClassInfo] = field(default_factory=list)
    imports: list[ImportInfo] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


# =============================================================================
# PYTHON AST PARSER
# =============================================================================

class PythonASTParser:
    """
    Parses Python source files using tree-sitter.
    """
    # parse the python source code 
    def __init__(self):
        self.PY_LANGUAGE = Language(tspython.language())
        self.parser = Parser(self.PY_LANGUAGE)
    # read python files --> syntax tree --> coorsdinates the Import , classes , func, return the file analysis 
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
    # Finds Python import and from ... import ... statements and stores them as ImportInfo.
    def _extract_imports(self, root_node, analysis: FileAnalysis):
        for node in self._walk_tree(root_node):
            if node.type == "import_statement":
                for child in node.children:
                    if child.type == "dotted_name":
                        module_name = child.text.decode("utf-8")
                        analysis.imports.append(ImportInfo(
                            module=module_name,
                            names=[module_name.split(".")[-1]],
                            is_from_import=False,
                        ))
                    elif child.type == "aliased_import":
                        dotted = child.child_by_field_name("name")
                        alias_node = child.child_by_field_name("alias")
                        if dotted:
                            module_name = dotted.text.decode("utf-8")
                            alias = alias_node.text.decode("utf-8") if alias_node else None
                            analysis.imports.append(ImportInfo(
                                module=module_name,
                                names=[module_name.split(".")[-1]],
                                is_from_import=False,
                                alias=alias,
                            ))

            elif node.type == "import_from_statement":
                module_node = node.child_by_field_name("module_name")
                module_name = module_node.text.decode("utf-8") if module_node else "unknown"

                imported_names = []
                for child in node.children:
                    if child.type == "dotted_name" and child != module_node:
                        imported_names.append(child.text.decode("utf-8"))
                    elif child.type == "aliased_import":
                        name_node = child.child_by_field_name("name")
                        if name_node:
                            imported_names.append(name_node.text.decode("utf-8"))

                if not imported_names:
                    for child in node.children:
                        if child.type == "wildcard_import":
                            imported_names.append("*")

                analysis.imports.append(ImportInfo(
                    module=module_name,
                    names=imported_names,
                    is_from_import=True,
                ))
    # Finds function definitions and records their names, line ranges, decorators and function calls.
    def _extract_functions(self, root_node, analysis: FileAnalysis, file_path: str):
        for node in self._walk_tree(root_node):
            if node.type == "function_definition":
                name_node = node.child_by_field_name("name")
                if not name_node:
                    continue

                func_name = name_node.text.decode("utf-8")

                decorators = []
                parent = node.parent
                if parent and parent.type == "decorated_definition":
                    for child in parent.children:
                        if child.type == "decorator":
                            dec_text = child.text.decode("utf-8").lstrip("@")
                            if "(" in dec_text:
                                dec_text = dec_text[:dec_text.index("(")]
                            decorators.append(dec_text)

                calls = self._extract_calls_from_node(node)

                analysis.functions.append(FunctionInfo(
                    name=func_name,
                    file_path=file_path,
                    line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    calls=calls,
                    decorators=decorators,
                ))
    # Finds class definitions, parent classes, decorators and methods.
    def _extract_classes(self, root_node, analysis: FileAnalysis, file_path: str):
        for node in self._walk_tree(root_node):
            if node.type == "class_definition":
                name_node = node.child_by_field_name("name")
                if not name_node:
                    continue

                class_name = name_node.text.decode("utf-8")

                bases = []
                superclasses_node = node.child_by_field_name("superclasses")
                if superclasses_node:
                    for arg in superclasses_node.children:
                        if arg.type in ["identifier", "attribute"]:
                            bases.append(arg.text.decode("utf-8"))

                decorators = []
                parent = node.parent
                if parent and parent.type == "decorated_definition":
                    for child in parent.children:
                        if child.type == "decorator":
                            dec_text = child.text.decode("utf-8").lstrip("@")
                            if "(" in dec_text:
                                dec_text = dec_text[:dec_text.index("(")]
                            decorators.append(dec_text)

                methods = []
                body_node = node.child_by_field_name("body")
                if body_node:
                    for child in body_node.children:
                        target = child
                        if child.type == "decorated_definition":
                            for grandchild in child.children:
                                if grandchild.type == "function_definition":
                                    target = grandchild
                                    break
                        if target.type == "function_definition":
                            meth_name_node = target.child_by_field_name("name")
                            if meth_name_node:
                                methods.append(meth_name_node.text.decode("utf-8"))

                analysis.classes.append(ClassInfo(
                    name=class_name,
                    file_path=file_path,
                    line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    methods=methods,
                    bases=bases,
                    decorators=decorators,
                ))
    # extracts func calls 
    def _extract_calls_from_node(self, node) -> list[str]:
        calls = []
        for child in self._walk_tree(node):
            if child.type == "call":
                func_node = child.child_by_field_name("function")
                if func_node:
                    call_name = self._get_call_name(func_node)
                    if call_name:
                        calls.append(call_name)
        seen = set()
        return [c for c in calls if not (c in seen or seen.add(c))]
    # Converts a Tree-sitter call node into a readable name, such as print or self.save.
    def _get_call_name(self, func_node) -> Optional[str]:
        if func_node.type == "identifier":
            return func_node.text.decode("utf-8")
        elif func_node.type == "attribute":
            full_text = func_node.text.decode("utf-8")
            if full_text.startswith("self."):
                return full_text[5:]
            return full_text
        return None
    # recursive func to call every node in syntax tree 
    def _walk_tree(self, node):
        yield node
        for child in node.children:
            yield from self._walk_tree(child)


# =============================================================================
# JAVASCRIPT AST PARSER
# =============================================================================

class JavaScriptASTParser:
    """
    Parses JavaScript source files (.js, .jsx, .mjs, .cjs) using tree-sitter.
    Extracts:
      - function_declaration (function foo() {})
      - arrow functions & expressions assigned to variables (const bar = () => {})
      - method_definition inside classes and object literals
      - class_declaration with heritage (extends Base)
      - ES Modules imports (import X from 'y') and CommonJS (require('y'))
      - Call expressions (foo(), obj.bar())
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
            # 1. ES6 Imports: import foo from 'bar' or import { a, b as c } from 'bar'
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
                    # Side-effect import: import 'styles.css'
                    names = [Path(module_name).stem]

                analysis.imports.append(ImportInfo(
                    module=module_name,
                    names=names,
                    is_from_import=True,
                ))

            # 2. CommonJS: const foo = require('bar') or const { a, b } = require('bar')
            elif node.type == "variable_declarator":
                val = node.child_by_field_name("value")
                if val and val.type == "call_expression":
                    fn_node = val.child_by_field_name("function")
                    args_node = val.child_by_field_name("arguments")
                    if fn_node and fn_node.text.decode("utf-8") == "require" and args_node:
                        # Find string argument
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
            # 1. Standard function declaration: function foo() {}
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

            # 2. Variable declarations assigning functions: const foo = () => {} or const bar = function() {}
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

            # 3. Class method definitions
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


# =============================================================================
# MULTI-LANGUAGE CODEBASE PARSER
# =============================================================================

class CodebaseASTParser:
    """
    Unified AST Parser supporting Python and JavaScript.
    Automatically routes files to the appropriate parser based on extension.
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
        p = Path(file_path)
        ext = p.suffix.lower()

        if ext in self.PYTHON_EXTENSIONS:
            return self.py_parser.parse_file(file_path)
        elif ext in self.JAVASCRIPT_EXTENSIONS:
            if self.js_parser is not None:
                return self.js_parser.parse_file(file_path)
            else:
                analysis = FileAnalysis(file_path=str(p.resolve()))
                analysis.errors.append("JavaScript parser not available. Install tree-sitter-javascript.")
                return analysis
        else:
            analysis = FileAnalysis(file_path=str(p.resolve()))
            analysis.errors.append(f"Unsupported file extension: {ext}")
            return analysis


# =============================================================================
# REPO PARSER
# =============================================================================

class RepoParser:
    """
    Walks an entire repository directory and parses every Python and JavaScript file.
    """

    DEFAULT_EXCLUDE = [
        "tests", "test", "venv", ".venv", "__pycache__",
        ".git", "node_modules", ".tox", "docs", "examples", "dist", "build",
    ]

    SUPPORTED_EXTENSIONS = {".py", ".js", ".jsx", ".mjs", ".cjs"}

    def __init__(self):
        self.parser = CodebaseASTParser()

    def parse_repo(self, repo_path: str, exclude_dirs: list[str] = None, progress_cb=None) -> list[FileAnalysis]:
        if exclude_dirs is None:
            exclude_dirs = self.DEFAULT_EXCLUDE

        repo_path = Path(repo_path).resolve()
        source_files = []
        for root, dirs, files in os.walk(repo_path):
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            for f in files:
                if Path(f).suffix.lower() in self.SUPPORTED_EXTENSIONS:
                    source_files.append(os.path.join(root, f))

        print(f"Found {len(source_files)} supported source files in {repo_path}")

        total = len(source_files)
        results = []
        for i, file_path in enumerate(source_files, 1):
            results.append(self.parser.parse_file(file_path))
            if progress_cb:
                progress_cb(f"Parsing source files with tree-sitter ({i}/{total})")

        return results


# =============================================================================
# MAIN — run standalone for testing
# =============================================================================

if __name__ == "__main__":
    import sys
    from rich.console import Console
    from rich.table import Table

    console = Console()

    target = sys.argv[1] if len(sys.argv) > 1 else __file__

    if os.path.isfile(target):
        console.print(f"\n[bold cyan]Parsing file:[/] {target}\n")
        p = CodebaseASTParser()
        result = p.parse_file(target)

        if result.functions:
            t = Table(title="Functions", show_lines=True)
            t.add_column("Name", style="green")
            t.add_column("Lines", style="yellow")
            t.add_column("Calls", style="cyan")
            t.add_column("Decorators", style="magenta")
            for func in result.functions:
                t.add_row(
                    func.name,
                    f"{func.line}-{func.end_line}",
                    ", ".join(func.calls) or "—",
                    ", ".join(func.decorators) or "—",
                )
            console.print(t)

        if result.classes:
            t = Table(title="Classes", show_lines=True)
            t.add_column("Name", style="green")
            t.add_column("Bases", style="yellow")
            t.add_column("Methods", style="cyan")
            for cls in result.classes:
                t.add_row(
                    cls.name,
                    ", ".join(cls.bases) or "—",
                    ", ".join(cls.methods) or "—",
                )
            console.print(t)

        if result.imports:
            t = Table(title="Imports", show_lines=True)
            t.add_column("Module", style="green")
            t.add_column("Names", style="cyan")
            t.add_column("Type", style="yellow")
            for imp in result.imports:
                t.add_row(
                    imp.module,
                    ", ".join(imp.names) or "—",
                    "from/destructured" if imp.is_from_import else "direct/require",
                )
            console.print(t)

        for err in result.errors:
            console.print(f"[red]⚠ {err}[/]")

    elif os.path.isdir(target):
        console.print(f"\n[bold cyan]Parsing repo:[/] {target}\n")
        repo_parser = RepoParser()
        results = repo_parser.parse_repo(target)

        total_funcs = sum(len(r.functions) for r in results)
        total_classes = sum(len(r.classes) for r in results)
        total_imports = sum(len(r.imports) for r in results)
        console.print(f"Files:    {len(results)}")
        console.print(f"Functions:{total_funcs}")
        console.print(f"Classes:  {total_classes}")
        console.print(f"Imports:  {total_imports}")

        out_dir = Path(__file__).resolve().parent / "results"
        out_dir.mkdir(exist_ok=True)
        repo_name = Path(target).name
        out_path = out_dir / f"{repo_name}_ast.json"
        with open(out_path, "w") as f:
            json.dump([asdict(r) for r in results], f, indent=2)
        console.print(f"\n[green]Saved:[/] {out_path}")

    else:
        console.print(f"[red]'{target}' is not a valid file or directory.[/]")
