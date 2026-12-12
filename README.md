
# GraphWeave - Hybrid RAG for Codebase Comprehension

Ask natural-language questions about any GitHub repository and get answers grounded in its **real code and architecture**.

You paste a repo URL → it's cloned → you choose a pipeline to index it → you ask questions → an LLM answers with citations to actual source files and call paths.

---

## Quick Start

The project provides two startup scripts depending on your operating system.

### Windows

```bat
start.bat
```

Creates the local `.venv`, installs dependencies from `requirements.txt`, and launches the web app.

Open: http://localhost:8000

### Ubuntu / Linux

```sh
./start.sh
```

Creates the local `.venv`, installs dependencies from `requirements.txt`, and launches the web app.

Open: http://localhost:8000

### Manual Setup (Optional)

**Windows:**

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

**Linux / Ubuntu:**

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

### Configuration

Copy the template and add your API key.

**Windows:**

```bat
copy .env.example .env
```

**Linux / Ubuntu:**

```sh
cp .env.example .env
```

The single shared `.env` lives at the **project root** (all pipelines + the web app read it).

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

## The Three Pipelines

You can pick any of them for both indexing and querying.

### 1. Semantic Pipeline — *"How does this work?"*

- Chunks every source file into line-based snippets.
- Embeds them into **ChromaDB** (vector store).
- On query: vector search finds the most relevant code, which is handed to the LLM.

```sh
python 'Semantic Pipeline/cli.py' index repos/GeoEncrypt-Pro
python 'Semantic Pipeline/cli.py' ask repos/GeoEncrypt-Pro "How does authentication work?"
```

### 2. Graph Pipeline — *"What breaks if I change X?"*

- Parses Python/JS with **tree-sitter** into an AST JSON (`results/<repo>_graph_ast.json`) capturing functions, classes, imports, and call edges.
- Builds a **NetworkX** directed graph (nodes: files/classes/functions; edges: `contains`, `calls`, `inherits`).
- On query: maps your question to graph node(s), traverses **backward** (impact / who-calls) or **forward** (dependencies / what-it-calls), scores risk by in-degree, and feeds the call paths to the LLM.

```sh
python 'Graph Pipeline/cli.py' index repos/GeoEncrypt-Pro
python 'Graph Pipeline/cli.py' ask results/GeoEncrypt-Pro_graph_ast.json "What breaks if I change X?"
python 'Graph Pipeline/cli.py' graph results/GeoEncrypt-Pro_graph_ast.json
```

### 3. Hybrid Pipeline — Best of Both

- Fuses **graph call paths** (structure) and ChromaDB vector search (source text) into one LLM prompt, so it answers both "what breaks?" and "how does it work?"

```sh
python 'Hybrid Pipeline/cli.py' index repos/GeoEncrypt-Pro
python 'Hybrid Pipeline/cli.py' ask repos/GeoEncrypt-Pro "Explain the request lifecycle"
```

| Question type | Semantic | Graph | Hybrid |
|---|---|---|---|
| "How does X work internally?" | ✅ | ❌ | ✅ |
| "What breaks if I change X?" | ❌ | ✅ | ✅ |
| "What is the risk of modifying Y?" | ❌ | ✅ | ✅ |

---

## Folder Layout

```text
Hybrid-Rag-For-Codebase-Comprehension/
├── app.py                 # Web app (FastAPI + single-page UI)
├── requirements.txt       # Shared dependency list
├── README.md              # Project documentation
├── .env.example           # Configuration template
├── .gitignore
├── start.bat              # Windows launcher
├── start.sh               # Ubuntu/Linux launcher
├── Graph Pipeline/        # tree-sitter AST + NetworkX graph + LLM
├── Hybrid Pipeline/       # Graph + semantic fusion
├── Semantic Pipeline/     # Vector search over source chunks
├── repos/                 # Cloned repositories (regenerated)
├── results/               # AST JSON outputs (regenerated)
└── chroma_data/            # ChromaDB vector store (regenerated)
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
- **API key required** — both for chat generation and embeddings (`text-embedding-3-small`), so configure your `.env` before indexing.
