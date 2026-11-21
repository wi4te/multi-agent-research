# Multi-Agent Research Assistant

A production-grade AI research assistant that uses multiple specialized agents to collaboratively research, draft, and refine answers to complex questions.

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

**Tech Stack:**

| Component | Technology | Purpose |
|-----------|-----------|---------|
| API Server | FastAPI + Uvicorn | REST API endpoints |
| Agent Orchestration | LangGraph | Multi-agent workflow graph |
| LLM | AWS Bedrock (Claude) | Language model for all agents |
| Embeddings | AWS Bedrock (Titan, 1536-dim) | Embedding for document chunks & queries |
| Vector Database | PostgreSQL + pgvector | Chunk storage & LLM-invoked similarity search |
| Web Search | DuckDuckGo (`ddgs`, keyless) | LLM-invoked live web search tool |
| Tool Use | LangChain function calling (`bind_tools`) | Bounded tool loop in the Researcher agent |
| Observability | Structured request logging | Latency, token usage, estimated cost |
| Containerization | Docker + Docker Compose | Local development & deployment |
| CI/CD | GitHub Actions + AWS ECR | Automated build & deploy |
| Hosting | AWS EC2 | Cloud deployment |

## Agents

- **Planner** - Decomposes the question into focused sub-tasks
- **Researcher** - LLM-driven tool use: invokes vector-search and web-search tools via function calling, then synthesizes findings
- **Writer** - Synthesizes research findings into a coherent answer
- **Critic** - Reviews the draft and decides if revision is needed

## Document Ingestion

`POST /documents` ingests self-supplied text: it splits the input into
overlapping word-boundary chunks (default 1000 chars, 200 overlap), embeds
each chunk with Titan (1536-dim), and stores one row per chunk so long
documents are retrieved at chunk granularity.

## Local Development

### Prerequisites

- Docker & Docker Compose
- (Optional) Python 3.11+ for local development without Docker

### Quick Start

```bash
# Clone the repository
git clone https://github.com/wi4te/multi-agent-research.git
cd multi-agent-research

# Copy environment template
cp .env.example .env

# Start all services (app + database)
docker compose up --build
```

The app will be available at `http://localhost:8000`.

### Mock Mode

By default, the app runs in **mock mode** (set in `.env.example`), which returns placeholder responses without requiring AWS credentials. This is useful for testing the API and workflow logic. Web search also returns placeholder results in mock mode, so no network access is needed.

To use real AWS Bedrock responses and live DuckDuckGo search, set `MOCK_MODE=false` in your `.env` file and configure your AWS credentials.

### Seeding the Knowledge Base

After starting the services, populate the vector database with sample documents:

```bash
docker compose exec app python scripts/seed_data.py
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Service health check and status |
| `GET` | `/health` | Health check |
| `POST` | `/research` | Submit a research question |
| `POST` | `/documents` | Ingest text: chunk, embed, and store in the vector DB |
| `GET` | `/search?q=...` | Search the vector database |

### Example: Ingest a Document

```bash
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"content": "Long text to ingest...", "source": "my_notes.txt"}'
```

Response:

```json
{"status": "ok", "chunks_stored": 3}
```

### Example: Vector Search

```bash
curl "http://localhost:8000/search?q=vector%20databases&k=5"
```

### Example: Research Query

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG and how does it work with vector databases?"}'
```

Response:

```json
{
  "question": "What is RAG and how does it work with vector databases?",
  "plan": ["Define key concepts...", "Research current approaches...", "Identify applications..."],
  "research_findings": "...",
  "draft_answer": "...",
  "final_answer": "...",
  "iterations": 1,
  "status": "complete"
}
```

## Project Structure

```
multi_agent_research/
├── agents/             # Agent implementations
│   ├── planner.py      # Decomposes questions into sub-tasks
│   ├── researcher.py   # RAG + web search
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
├── scripts/            # Utility scripts
│   └── seed_data.py    # Populate vector DB with sample docs
├── tests/              # Test suite
│   └── test_basic.py   # Unit tests
├── .github/workflows/  # CI/CD pipeline
│   └── deploy.yml      # GitHub Actions workflow
├── main.py             # FastAPI application entry point
├── Dockerfile          # Container image definition
├── docker-compose.yml  # Service orchestration
├── requirements.txt    # Production dependencies
└── requirements-dev.txt # Development dependencies
```

## Monitoring

Every `/research` request is logged on completion with:

- **Latency** (ms, wall-clock across the full agent workflow)
- **Token usage** (input/output, summed across all agent LLM calls)
- **Estimated cost** (USD, at Bedrock list prices; override via
  `LLM_INPUT_PRICE_PER_1K` / `LLM_OUTPUT_PRICE_PER_1K`)

```
INFO: research_request question='What is RAG...' latency_ms=12400 input_tokens=3820 output_tokens=1902 est_cost_usd=0.04095
```

Cost figures are estimates based on list pricing, not billing data.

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

## License

MIT
