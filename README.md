# Hybrid RAG for Codebase Comprehension

Ask natural-language questions about any GitHub repository and get answers grounded in its **real code and architecture**.

You paste a repo URL → it's cloned → you choose a pipeline to index it → you ask questions → an LLM answers with citations to actual source files and call paths.

---

## Quick start (Ubuntu / Linux)

```sh
./start.sh
# creates .venv + installs requirements, then opens:
#   http://localhost:8000
```

`start.sh` is the Linux replacement for the old Windows-only `start.bat`. It creates a local virtual environment, installs the single shared `requirements.txt`, and launches the web app.

If you prefer to run it manually:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

### Configuration

Copy the template and add your API key:

```sh
cp .env.example .env
```

The single shared `.env` lives at the **project root** (all pipelines + the web app read it):

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | Chat API key. OpenAI (`sk-...`) or OpenRouter (`sk-or-...`) |
| `OPENAI_BASE_URL` | For OpenRouter: `https://openrouter.ai/api/v1` |
| `CHAT_MODEL` | Answer model, e.g. `openai/gpt-4o-mini` |
| `EMBEDDING_MODEL` | Embeddings: `openai/text-embedding-3-small` (OpenRouter) or `text-embedding-3-small` (OpenAI) |

---

## What it does

| Step | How |
|---|---|
| **1. Clone** | `git clone` into `repos/<name>/` |
| **2. Index** | Choose a pipeline to parse the code |
| **3. Query** | Ask a question; the chosen pipeline retrieves evidence |
| **4. Answer** | An LLM writes a grounded answer with citations |

---

## The three pipelines

You can pick any of them for both indexing and querying.

### 1. Semantic Pipeline  — *"how does this work?"*
- Chunks every source file into line-based snippets.
- Embeds them into **ChromaDB** (vector store) using local embeddings.
- On query: vector search finds the most relevant code, which is handed to the LLM.

```sh
python 'Semantic Pipeline/cli.py' index repos/GeoEncrypt-Pro
python 'Semantic Pipeline/cli.py' ask  repos/GeoEncrypt-Pro "How does authentication work?"
```

### 2. Graph Pipeline  — *"what breaks if I change X?"*
- Parses Python/JS with **tree-sitter** into an AST JSON (`results/<repo>_graph_ast.json`) capturing functions, classes, imports, and call edges.
- Builds a **NetworkX** directed graph (nodes: files/classes/functions; edges: `contains`, `calls`, `inherits`).
- On query: maps your question to graph node(s), traverses **backward** (impact / who-calls) or **forward** (dependencies / what-it-calls), scores risk by in-degree, and feeds the call paths to the LLM.

```sh
python 'Graph Pipeline/cli.py' index repos/GeoEncrypt-Pro
python 'Graph Pipeline/cli.py' ask   results/GeoEncrypt-Pro_graph_ast.json "What breaks if I change X?"
python 'Graph Pipeline/cli.py' graph results/GeoEncrypt-Pro_graph_ast.json   # stats
```

### 3. Hybrid Pipeline  — best of both
- Fuses **graph call paths** (structure) **and** Chroma vector search (source text) into one LLM prompt, so it answers both "what breaks?" and "how does it work?"

```sh
python 'Hybrid Pipeline/cli.py' index repos/GeoEncrypt-Pro
python 'Hybrid Pipeline/cli.py' ask   results/GeoEncrypt-Pro_hybrid_ast.json "Explain the request lifecycle"
```

| Question type | Semantic | Graph | Hybrid |
|---|---|---|---|
| "How does X work internally?" | ✅ | ❌ | ✅ |
| "What breaks if I change X?" | ❌ | ✅ | ✅ |
| "What is the risk of modifying Y?" | ❌ | ✅ | ✅ |

---

## Folder layout

```
Hybrid-Rag-For-Codebase-Comprehension/
├── app.py                 # Web app (FastAPI + single-page UI)
├── requirements.txt       # Single shared dependency list
├── README.md              # This file
├── .env / .env.example    # Config (secret key lives in .env, not committed)
├── .gitignore
├── start.sh               # Ubuntu/Linux launcher
├── Graph Pipeline/        # tree-sitter AST + NetworkX graph + LLM
├── Hybrid Pipeline/       # graph + semantic fusion
├── Semantic Pipeline/     # vector search over source chunks
├── repos/                 # cloned repositories (regenerated)
├── results/               # AST JSON outputs (regenerated)
└── chroma_data/           # ChromaDB vector store (regenerated)
```

---

## Web API

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/clone` | POST | Clone a GitHub repo into `repos/` |
| `/api/repos` | GET | List cloned repos |
| `/api/index` | POST | Index a repo with `semantic` / `graph` / `hybrid` |
| `/api/query` | POST | Ask a question with a chosen pipeline |
| `/api/results` | GET | List generated AST JSON files |

---

## Limitations

- **Languages:** Python & JavaScript are parsed into the graph; the Semantic pipeline chunks many more languages (`py, js, ts, java, go, rust, c, cpp, ...`).
- **Static analysis only** — dynamic calls (`func = factory(); func()`) aren't in the graph.
- **Graph is best for structure** — it can't explain internal logic (use Semantic/Hybrid for that).
- **API key required** — both for chat generation and for embeddings (`text-embedding-3-small`), so set it in `.env` before indexing.