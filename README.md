# RegulationCheck Engine (`regulation-check-engine`)

AI engine for RegulationCheck — an agentic compliance platform for Indian and EU regulatory frameworks (DPDP Act 2023, India Labour Codes, GDPR).

This service runs the LangGraph multi-agent graph, handles PDF ingestion, serves SSE-streamed chat responses, and exposes compliance tools via MCP. It is called by `regulation-check-api` and streams results directly to the frontend.

```
regulation-check-api  →  POST /ingest          (document bytes)
regulation-check-api  →  POST /chat/stream     (query + tenant context)
               ↓  SSE tokens stream back
regulation-check-web  ←  real-time compliance answer
```

---

## What this service does

| Responsibility | Detail |
|---|---|
| **Agentic RAG** | LangGraph graph: route → retrieve → rerank → domain agents → synthesise |
| **PDF ingestion** | Marker (PDF→JSON) → section chunking → Gemini embeddings → Qdrant + PostgreSQL |
| **SSE streaming** | Streams trace events, tokens, and final results to the frontend in real time |
| **Domain agents** | DPDP, Labour, and GDPR specialists — each runs a tool-calling loop with 5 iterations max |
| **Prompt management** | Fetches prompts from Langfuse; falls back to local `.txt` files if unreachable |
| **MCP server** | Exposes 9 compliance tools via FastMCP (stdio transport) — callable by Claude Desktop or any MCP client |
| **A2A protocol** | Domain agents can run as independent A2A servers (ports 8002–8004); orchestrator discovers and calls them |
| **Guardrails** | Input guard (blocks off-topic queries) + output guard (verifies citations exist in retrieved sections) |
| **Semantic cache** | LangCache/Redis deduplication — similar queries skip the LLM entirely |
| **Observability** | Langfuse tracing + span-level logging for every graph node |
| **Evals** | DeepEval test suite for faithfulness, answer relevancy, and citation accuracy |

---

## Architecture — LangGraph compliance graph

![Compliance Graph](compliance_graph.png)

```
User query
    ↓
[router]       — classifies query into domains: dpdp | labour | gdpr
    ↓
[retriever]    — hybrid vector + BM25 search across Qdrant
    ↓
[reranker]     — Cohere reranker to sort retrieved chunks
    ↓  (parallel fan-out based on router output)
[dpdp_agent]   [labour_agent]   [gdpr_agent]
    ↓                ↓                ↓
    — each runs its own tool-calling loop (max 5 iterations)
    — tools: regulation search, SDF check, document search, profile lookup
    ↓  (fan-in — results merged via LangGraph Annotated[list, add])
[synthesis]    — merges domain analyses into a single answer
    ↓
[answer_streamer] — streams tokens to frontend via SSE
```

Each domain node is **A2A-aware**: with `A2A_MODE=true` it delegates to a remote A2A server; otherwise it runs in-process.

---

## Project structure

```
regulation-check-engine/
├── app/
│   ├── main.py                   # FastAPI app — /chat/stream, /ingest, /eval/run, /report/generate
│   ├── config.py                 # Pydantic Settings (all env vars)
│   ├── graph/
│   │   ├── compliance_graph.py   # LangGraph graph definition + A2A-aware node wrappers
│   │   ├── state.py              # AgentState TypedDict
│   │   ├── router_agent.py       # Domain classifier (dpdp | labour | gdpr)
│   │   ├── retriever.py          # Hybrid search node
│   │   ├── reranker.py           # Cohere reranker node
│   │   ├── dpdp_agent.py         # DPDP tool-calling agent
│   │   ├── labour_agent.py       # Labour tool-calling agent
│   │   ├── gdpr_agent.py         # GDPR tool-calling agent
│   │   ├── synthesis_agent.py    # Multi-domain synthesiser
│   │   └── answer_streamer.py    # OpenAI token streamer
│   ├── ingest/
│   │   ├── pipeline.py           # PDF bytes → Marker → chunks → embed → Qdrant + PostgreSQL
│   │   ├── marker_client.py      # Marker API client (PDF → structured JSON)
│   │   ├── chunker.py            # Section-aware text splitter
│   │   ├── augmenter.py          # Adds context metadata to chunks before embedding
│   │   ├── embedder.py           # Gemini text-embedding-004 (batch)
│   │   └── qdrant_store.py       # Qdrant collection management + upsert/delete
│   ├── retrieval/
│   │   ├── hybrid.py             # Combines vector + BM25 scores
│   │   ├── vector_search.py      # Qdrant dense vector search
│   │   ├── bm25_search.py        # Sparse keyword search
│   │   └── graph_search.py       # (LightRAG graph-based retrieval — optional)
│   ├── tools/
│   │   ├── mcp_server.py         # FastMCP server — 9 compliance tools via stdio
│   │   ├── dpdp_tools.py         # DPDP LangChain tools (search_dpdp_act, check_sdf_status)
│   │   ├── labour_tools.py       # Labour LangChain tools (ctc_compliance, esic_check)
│   │   ├── gdpr_tools.py         # GDPR LangChain tools (transfer_legality, lawful_basis)
│   │   ├── document_search.py    # Company document search tool
│   │   ├── profile_lookup.py     # Tenant profile lookup tool
│   │   └── shared_tools.py       # Tools available to all domain agents
│   ├── a2a/
│   │   ├── types.py              # A2A protocol Pydantic models (AgentCard, Task, JSON-RPC)
│   │   ├── server_base.py        # FastAPI factory: /.well-known/agent.json + POST /tasks
│   │   ├── client.py             # A2A client: discovery + task submission via httpx
│   │   └── servers/
│   │       ├── dpdp_server.py    # DPDP A2A server (port 8002)
│   │       ├── labour_server.py  # Labour A2A server (port 8003)
│   │       └── gdpr_server.py    # GDPR A2A server (port 8004)
│   ├── prompts/
│   │   ├── langfuse_prompts.py   # Fetches prompts from Langfuse; falls back to .txt files
│   │   ├── router.txt            # Router prompt fallback
│   │   ├── synthesis.txt         # Synthesis prompt fallback
│   │   ├── dpdp_specialist.txt   # DPDP system prompt fallback
│   │   ├── labour_specialist.txt # Labour system prompt fallback
│   │   └── gdpr_specialist.txt   # GDPR system prompt fallback
│   ├── guards/
│   │   ├── input_guard.py        # Blocks off-topic / adversarial queries
│   │   └── output_guard.py       # Verifies citations exist in retrieved sections
│   ├── cache/
│   │   └── semantic_cache.py     # LangCache/Redis semantic deduplication
│   ├── tracing/
│   │   ├── setup.py              # Langfuse callback handler setup
│   │   └── langfuse_spans.py     # Manual span helpers for custom events
│   ├── memory/
│   │   └── conversation_store.py # Short-term conversation history (LangGraph checkpointer)
│   ├── llm/
│   │   └── provider.py           # LLM abstraction with failover (OpenAI primary)
│   └── utils/
│       ├── retry.py              # Tenacity retry decorator
│       ├── circuit_breaker.py    # Circuit breaker for LLM / external calls
│       └── exceptions.py         # Custom exception hierarchy
├── evals/
│   ├── datasets/                 # Golden Q&A pairs for offline evaluation
│   ├── metrics/                  # Custom DeepEval metrics
│   ├── run_full_suite.py         # Runs full eval suite + reports to Langfuse
│   └── langfuse_reporter.py      # Pushes eval scores to Langfuse datasets
├── data/                         # Auto-created — section_registry.json (output guard)
├── .env
├── .env.example
└── pyproject.toml
```

---

## Prerequisites

- Python 3.11+
- PostgreSQL 15+ (shared with `regulation-check-api`)
- Qdrant (local Docker or cloud)
- OpenAI API key (primary LLM — `gpt-4o-mini`)
- Google API key (embeddings — `text-embedding-004`)
- Cohere API key (reranker)
- Marker API key (PDF extraction)
- Langfuse account (optional — prompts + tracing)
- LangCache/Redis (optional — semantic cache)

---

## Setup

### 1. Create virtual environment

```bash
cd regulation-check-engine
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -e .
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env`:

```env
# LLM
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...          # Gemini embeddings

# Retrieval
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=             # leave empty for local Qdrant

# Database (same PostgreSQL as regulation-check-api)
DATABASE_URL=postgresql://user:password@localhost:5432/palancheck

# PDF extraction
MARKER_API_KEY=...

# Reranker
COHERE_API_KEY=...

# Langfuse (optional — prompts + tracing)
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com

# Semantic cache (optional)
LANGCACHE_API_URL=
LANGCACHE_CACHE_ID=
LANGCACHE_API_KEY=
LANGCACHE_SIMILARITY_THRESHOLD=0.92

# CORS
CORS_ORIGINS=http://localhost:3000

# A2A mode (set true to route domain agents to separate servers)
A2A_MODE=false
DPDP_AGENT_URL=http://localhost:8002
LABOUR_AGENT_URL=http://localhost:8003
GDPR_AGENT_URL=http://localhost:8004
```

### 3. Start Qdrant locally (if not using cloud)

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 4. Start the engine

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

---

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/chat/stream` | SSE-streamed compliance chat |
| `POST` | `/ingest` | Ingest a PDF/DOCX document |
| `DELETE` | `/documents/{id}` | Delete document vectors from Qdrant |
| `POST` | `/eval/run` | Run the DeepEval evaluation suite |
| `POST` | `/report/generate` | Generate a structured compliance report |

### Chat stream request

```bash
curl -N -X POST http://localhost:8001/chat/stream \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Does NovaPay need a DPO under the DPDP Act?",
    "tenant_id": "11111111-1111-1111-1111-111111111111",
    "tenant_profile": {
      "company_name": "NovaPay",
      "industry": "fintech",
      "jurisdiction": "IN",
      "employee_count": 120
    }
  }'
```

### SSE event types

| Event | Payload | Description |
|-------|---------|-------------|
| `trace` | `{"step": "router", "status": "running\|done"}` | Graph node progress |
| `token` | `"<text chunk>"` | Streamed answer token |
| `warning` | `{"type": "...", "message": "...", "severity": "..."}` | Non-fatal warnings |
| `done` | Full result JSON | Final answer, citations, findings, domain scores |
| `error` | `{"message": "...", "code": "..."}` | Fatal error |

---

## Prompt management (Langfuse)

Prompts are stored in Langfuse and fetched at runtime. Each has a local `.txt` fallback if Langfuse is unreachable.

| Langfuse name | Fallback file | Variables |
|---|---|---|
| `regulationcheck/router` | `router.txt` | `{{query}}`, `{{jurisdiction}}` |
| `regulationcheck/synthesis` | `synthesis.txt` | `{{domain_responses}}`, `{{query}}`, `{{company_name}}`, `{{jurisdiction}}` |
| `regulationcheck/dpdp-system` | hardcoded string | none |
| `regulationcheck/gdpr-system` | hardcoded string | none |
| `regulationcheck/labour-system` | hardcoded string | none |
| `regulationcheck/answer-streamer` | hardcoded string | none |

Create all 6 prompts in Langfuse UI → Prompts, set label `production`, use `{{double braces}}` for variables.

---

## A2A mode — running domain agents as separate services

By default (`A2A_MODE=false`) all domain agents run in-process. To run them as independent A2A servers:

```bash
# Terminal 1
python -m app.a2a.servers.dpdp_server    # port 8002

# Terminal 2
python -m app.a2a.servers.labour_server  # port 8003

# Terminal 3
python -m app.a2a.servers.gdpr_server    # port 8004

# Terminal 4 — engine with A2A routing on
A2A_MODE=true uvicorn app.main:app --port 8001 --reload
```

Verify a domain agent is live:

```bash
curl http://localhost:8002/.well-known/agent.json
```

If a domain server is unreachable, the engine falls back to in-process automatically — the chat never breaks.

---

## MCP server

Exposes 9 compliance tools via the Model Context Protocol (stdio transport), callable by Claude Desktop, the MCP Inspector, or any MCP-compatible client.

```bash
# Run as standalone stdio MCP server
python -m app.tools.mcp_server
```

Tools exposed: `search_regulation`, `check_sdf_status`, `calculate_ctc_compliance`, `check_esic_registration`, `check_data_transfer_legality`, `get_lawful_basis`, `search_company_documents`, `get_tenant_profile`, `get_compliance_score`.

```bash
# Test with direct call example
python -m app.tools.mcp_client_example direct

# Test wired into a LangGraph React agent
python -m app.tools.mcp_client_example langgraph
```

---

## Running evals

```bash
# Run full DeepEval suite and push results to Langfuse
python evals/run_full_suite.py

# Run a specific domain
python evals/run_full_suite.py --domain dpdp
```

---

## Auto-created directories

| Directory | Created by | Purpose |
|---|---|---|
| `data/` | `output_guard.py` on first startup | Stores `section_registry.json` for citation verification |
| `../uploads/` | `pipeline.py` on first ingest | Saves ingested PDF files (at `regulation-check/uploads/`) |

Neither needs to exist beforehand — both are created automatically with `mkdir(parents=True, exist_ok=True)`.

---

## Related services

| Service | Port | Role |
|---------|------|------|
| `regulation-check-web` | 3000 | Next.js frontend |
| `regulation-check-api` | 8000 | REST API + auth + DB |
| `regulation-check-engine` | 8001 | This service — AI engine + SSE |
| DPDP A2A agent | 8002 | Domain agent (A2A mode only) |
| Labour A2A agent | 8003 | Domain agent (A2A mode only) |
| GDPR A2A agent | 8004 | Domain agent (A2A mode only) |
| Qdrant | 6333 | Vector database |
| PostgreSQL | 5432 | Relational database |
