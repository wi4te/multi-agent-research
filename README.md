# Multi-Agent Research Assistant

A LangGraph-based research assistant where four specialized agents — Planner, Researcher, Writer, and Critic — collaboratively research, draft, and refine answers to complex questions through a stateful workflow graph. The Researcher uses LLM-driven function calling to interleave pgvector similarity search and DuckDuckGo web search, while every request is measured for latency, token usage, and estimated cost.

## Architecture

```
User Question
     |
     v
  Planner  -->  Researcher  -->  Writer  -->  Critic
     |              |              |            |
     |              |              |      [approved?]
     |              |              |       /       \
     |              |              |    YES         NO
     |              |              |     |           |
     |              |              |   END      Writer (revise)
     v              v              v
  Sub-tasks     Tool calls    Draft Answer
                (vector+web)  + Critique
```

- **Planner** decomposes the question into focused sub-tasks.
- **Researcher** runs a bounded tool loop (max 3 rounds): Claude decides when to call
  the **`vector_search_tool`** (pgvector cosine similarity, top-5) and the
  **`web_search_tool`** (DuckDuckGo, keyless) via `bind_tools` function calling,
  then synthesizes the results into findings.
- **Writer** drafts an answer from the findings, incorporating the Critic's
  feedback on revision passes.
- **Critic** reviews the draft and either approves it or routes it back to the
  Writer. The loop is capped by `max_iterations` (default 2 per request).

**Tech Stack:**

| Component | Technology | Purpose |
|-----------|-----------|---------|
| API Server | FastAPI + Uvicorn | REST API endpoints |
| Agent Orchestration | LangGraph | Multi-agent workflow graph |
| LLM | AWS Bedrock (Claude) | Language model for all agents |
| Embeddings | AWS Bedrock (Titan, 1536-dim) | Embedding for document chunks & queries |
| Vector Database | PostgreSQL + pgvector | Chunk storage & similarity search |
| Web Search | DuckDuckGo (`ddgs`, keyless) | Web search tool for the Researcher |
| Tool Use | LangChain function calling (`bind_tools`) | Bounded tool loop in the Researcher agent |
| Observability | Structured request logging | Latency, token usage, estimated cost |
| Containerization | Docker + Docker Compose | Local development & deployment |
| CI/CD | GitHub Actions + AWS ECR | Automated build & deploy |
| Hosting | AWS EC2 | Cloud deployment |

## Mock Mode

`MOCK_MODE=true` (the default in `.env.example`) replaces all external services
with deterministic stubs so the stack runs without AWS credentials, network
access for search, or an embedding budget:

| Component | In mock mode |
|-----------|--------------|
| Agent LLM calls (Claude via Bedrock) | Faked — a deterministic stub emits tool calls, then a final answer |
| Tool calling behavior | Simulated — the stub exercises the real tool loop and revision logic |
| Titan embeddings | Faked — hash-based 1536-dim vectors (deterministic per text) |
| Web search | Faked — returns placeholder results, no network call |
| FastAPI validation & routing | **Real** — request models, 400/422 errors, endpoint behavior |
| LangGraph orchestration & revision loop | **Real** — the full graph executes |
| Chunking logic | **Real** — `POST /documents` splits text identically |
| PostgreSQL + pgvector storage | **Real** — the database must be running; `/documents` and `/search` read/write it with mock embeddings |

Set `MOCK_MODE=false` and provide AWS credentials to switch to real Claude,
Titan embeddings, and live DuckDuckGo search.

## Setup

### Prerequisites

- **Docker Desktop** (includes Compose v2) — the primary way to run the stack
- **Git**
- Optional, for running tests without Docker: **Python 3.11** (matches the
  Docker image and CI; see [Limitations](#limitations) regarding other versions)

### Environment Variables

`cp .env.example .env` gives you a working mock-mode configuration. Key variables:

| Variable | Default | Required when |
|----------|---------|---------------|
| `MOCK_MODE` | `true` | Always set; `false` enables real Bedrock + live search |
| `DATABASE_URL` | `postgresql+psycopg://postgres:postgres@db:5432/research` | Compose injects this into the app container |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | — | `MOCK_MODE=false` only |
| `AWS_REGION` | `us-east-1` | `MOCK_MODE=false` only |
| `BEDROCK_MODEL_ID` | `anthropic.claude-3-5-sonnet-20241022-v2:0` | Optional override |
| `EMBEDDING_MODEL_ID` | `amazon.titan-embed-text-v1` | Optional override |
| `LLM_INPUT_PRICE_PER_1K` / `LLM_OUTPUT_PRICE_PER_1K` | `0.003` / `0.015` | Optional cost-estimation overrides |
| `ECR_REGISTRY` / `ECR_REPOSITORY` | — | EC2 deploy flow only (compose pulls from ECR) |

### Quick Start

```bash
git clone https://github.com/wi4te/multi-agent-research.git
cd multi-agent-research

cp .env.example .env

docker compose up --build
```

The API is then available at `http://localhost:8000`, with interactive docs at
`http://localhost:8000/docs`.

### Seeding the Knowledge Base

With the stack running, populate the vector database with seven sample AI/ML
documents:

```bash
docker compose exec app python scripts/seed_data.py
```

You can also ingest your own text (see [Document Ingestion](#api-endpoints)).

## API Endpoints

Verified 1:1 against the live OpenAPI schema served at `/docs`:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Service status and agent list |
| `GET` | `/health` | Health check |
| `POST` | `/research` | Run the multi-agent workflow on a question |
| `POST` | `/documents` | Document ingestion: chunk, embed, and store text |
| `GET` | `/search?q=...&k=...` | Search stored chunks by similarity |

### Example: Research Query

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG and how does it work with vector databases?"}'
```

Response (captured from an actual mock-mode run):

```json
{
  "question": "What is RAG and how does it work with vector databases?",
  "plan": [
    "Define the key concepts in: What is RAG and how does it work with vector databases?",
    "Research current approaches to: What is RAG and how does it work with vector databases?",
    "Identify practical applications of: What is RAG and how does it work with vector databases?"
  ],
  "research_findings": "Mock research findings synthesized from tool results.",
  "draft_answer": "# What is RAG and how does it work with vector databases?\n\nBased on the research...",
  "final_answer": "# What is RAG and how does it work with vector databases?\n\nBased on the research...",
  "iterations": 1,
  "status": "complete"
}
```

### Example: Document Ingestion

```bash
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"content": "Long text to ingest...", "source": "my_notes.txt"}'
```

Response:

```json
{"status": "ok", "chunks_stored": 3}
```

Text is split into overlapping word-boundary chunks (defaults: 1000 chars,
200 overlap), each chunk is embedded (Titan in production mode) and stored as
one row, so long documents are retrieved at chunk granularity.

### Example: Vector Search

```bash
curl "http://localhost:8000/search?q=vector%20databases&k=5"
```

## Monitoring

Every `/research` request is logged on completion with:

- **Latency** (ms, wall-clock across the full agent workflow)
- **Token usage** (input/output, summed across all agent LLM calls, including
  tool-loop iterations)
- **Estimated cost** (USD, at Bedrock list prices; override via
  `LLM_INPUT_PRICE_PER_1K` / `LLM_OUTPUT_PRICE_PER_1K`)

Log line format (illustrative values, not measured benchmarks):

```
INFO: research_request question='What is RAG...' latency_ms=12400 input_tokens=3820 output_tokens=1902 est_cost_usd=0.04095
```

Cost figures are estimates based on list pricing, not billing data.

## Tests and CI

Run the test suite locally (20 tests, no database or network required):

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests/ -v
```

The GitHub Actions pipeline ([`.github/workflows/deploy.yml`](.github/workflows/deploy.yml))
runs on every push and pull request, with three sequential jobs on pushes to `main`:

1. **test** — installs dependencies, runs `flake8` linting and `pytest` with
   `MOCK_MODE=true` (no AWS credentials needed in CI)
2. **build** — builds the Docker image and pushes it to AWS ECR, tagged with
   both the commit SHA and `latest`
3. **deploy** — SSHes into EC2, pulls the `latest` image from ECR, restarts
   the `app` container, and tails recent logs

A failing test stage blocks build and deploy.

## Evaluation Harness

`evaluation/` contains a labeled dataset (10 documents, 18 questions) and a
harness measuring **retrieval hit@5** and **tool-choice accuracy**:

```bash
python -m evaluation.run_eval           # structural: validate dataset + wiring (offline)
python -m evaluation.run_eval --full    # real metrics: needs MOCK_MODE=false, DB, AWS
```

Structural mode never touches the network or database and its report is
explicitly not a performance measurement. Real numbers come only from
`--full`; measure before and after any pipeline change. Artifacts
(`report.md`, `results.json`) are gitignored.

## Deployment

### CI/CD Pipeline

The GitHub Actions pipeline runs automatically on pushes to `main`:

1. **Test** - Runs linting (flake8) and unit tests (pytest)
2. **Build** - Builds a Docker image and pushes it to AWS ECR
3. **Deploy** - SSHs into EC2, pulls the latest image, and restarts the app

### AWS Setup

To deploy to your own AWS account:

1. **EC2 Instance** - Launch an Ubuntu instance with port 8000 open in the security group
2. **ECR Repository** - Create a repository named `multi-agent-research`
3. **IAM User** - Create a user with `AmazonEC2ContainerRegistryPowerUser` and `AmazonEC2FullAccess` policies
4. **GitHub Secrets** - Add the following secrets to your repository:

| Secret | Description |
|--------|-------------|
| `AWS_ACCESS_KEY_ID` | IAM user access key |
| `AWS_SECRET_ACCESS_KEY` | IAM user secret key |
| `ECR_REGISTRY` | ECR registry URI (e.g., `123456789.dkr.ecr.us-east-1.amazonaws.com`) |
| `EC2_HOST` | EC2 public IP address |
| `EC2_USER` | SSH username (e.g., `ubuntu`) |
| `EC2_SSH_KEY` | Base64-encoded SSH private key |

### Encoding the SSH Key for GitHub Secrets

```powershell
# Windows PowerShell
$content = Get-Content "path\to\your-key.pem" -Raw
$unixContent = $content -replace "`r`n", "`n"
[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($unixContent))
```

Copy the output and paste it as the `EC2_SSH_KEY` secret value.

### EC2 Instance Setup

On your EC2 instance:

```bash
# Install Docker
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-plugin
sudo usermod -aG docker $USER

# Clone the repo (for docker-compose.yml and .env)
git clone https://github.com/wi4te/multi-agent-research.git ~/multi_agent_research
cd ~/multi_agent_research

# Create .env with production settings
cat > .env << EOF
MOCK_MODE=false
DATABASE_URL=postgresql+psycopg://postgres:postgres@db:5432/research
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
AWS_REGION=us-east-1
ECR_REGISTRY=your_registry_uri
ECR_REPOSITORY=multi-agent-research
EOF
```

## Limitations

- **Not yet validated against live Bedrock.** The tool-calling loop, real
  Claude responses, and Titan embeddings are verified in mock mode and by unit
  tests; the live path has not been exercised end-to-end (AWS credentials
  currently unavailable). Cost and latency figures are estimates, not
  measurements.
- **Live web search untested in production mode.** The DuckDuckGo integration
  is implemented and mock-tested; real-network behavior needs validation.
- **No document parsing.** Ingestion accepts raw text only — no PDF, DOCX,
  HTML, or file-upload support.
- **No chunk-level metadata.** Chunks carry only an optional `source` string;
  there is no page/section/position tracking.
- **Local Python support is 3.11.** Non-Docker local runs are untested on other
  Python versions (dependency pins target 3.11, as in CI and Docker).
- **Single-instance deployment.** SSH-based deploys restart one container —
  no rolling updates, health-gated rollbacks, or managed database
  (pgvector runs in a Docker volume on the EC2 host).

## Project Structure

```
multi_agent_research/
├── agents/             # Agent implementations
│   ├── planner.py      # Decomposes questions into sub-tasks
│   ├── researcher.py   # LLM-driven tool loop (vector + web search)
│   ├── writer.py       # Drafts answers from research
│   └── critic.py       # Reviews and approves/requests revision
├── database/           # Database setup
│   ├── connection.py   # SQLAlchemy engine & initialization
│   └── models.py       # ORM models
├── graph/              # LangGraph workflow
│   └── workflow.py     # Agent orchestration graph
├── tools/              # Agent tools
│   ├── vector_search.py # Chunking + pgvector similarity search
│   └── web_search.py   # DuckDuckGo web search (mock in MOCK_MODE)
├── monitoring/         # Usage & cost tracking
│   └── usage.py        # Token extraction, cost estimation, request logging
├── evaluation/         # Eval harness (retrieval hit@5, tool-choice accuracy)
├── scripts/            # Utility scripts
│   └── seed_data.py    # Populate vector DB with sample docs
├── tests/              # Test suite (test_basic.py, test_eval.py)
├── .github/workflows/  # CI/CD pipeline
│   └── deploy.yml      # GitHub Actions workflow
├── main.py             # FastAPI application entry point
├── Dockerfile          # Container image definition
├── docker-compose.yml  # Service orchestration
├── requirements.txt    # Production dependencies
└── requirements-dev.txt # Development dependencies
```

## Author

Built and maintained by **Sai Pranav Reddy Thodima** — third-year B.Tech IT
student at IIEST Shibpur; solo developer of this project.

## License

MIT
