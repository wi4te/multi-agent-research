"""Evaluation dataset: known-answer documents and labeled questions.

Used by evaluation/run_eval.py to measure retrieval hit rate and
tool-choice accuracy. Documents use distinct topical vocabulary so a
correct embedding pipeline retrieves the right source; questions label
which tools a well-behaved Researcher agent should call.
"""

EVAL_SOURCE_PREFIX = "eval/"

DOCUMENTS = [
    {
        "id": "doc_rag",
        "source": EVAL_SOURCE_PREFIX + "rag.txt",
        "content": (
            "Retrieval-Augmented Generation (RAG) is an architecture that enhances "
            "large language models by retrieving relevant documents from an external "
            "knowledge base before generating a response. Instead of relying only on "
            "parametric knowledge learned during training, a RAG system embeds the user "
            "query, performs similarity search over a vector database, and injects the "
            "top matching passages into the LLM prompt. This grounds answers in "
            "verifiable sources, reduces hallucination, and allows knowledge updates "
            "without retraining the model. A typical RAG pipeline has three stages: "
            "ingestion (chunking documents and embedding each chunk), retrieval "
            "(vector similarity search at query time), and generation (the LLM "
            "synthesizes an answer conditioned on retrieved context)."
        ),
    },
    {
        "id": "doc_pgvector",
        "source": EVAL_SOURCE_PREFIX + "pgvector.txt",
        "content": (
            "pgvector is an open-source PostgreSQL extension that adds vector "
            "similarity search to a standard relational database. It introduces a "
            "vector column type and index types such as IVFFlat and HNSW. pgvector "
            "supports distance operators including cosine distance, L2 norm, and "
            "inner product. Teams can store embeddings directly alongside relational "
            "data, using one database for both transactional workloads and semantic "
            "search, which avoids operating a separate dedicated vector database. "
            "Cosine similarity search orders rows by the cosine distance operator, a "
            "common choice for text embedding retrieval where vector magnitude "
            "carries little meaning."
        ),
    },
    {
        "id": "doc_langgraph",
        "source": EVAL_SOURCE_PREFIX + "langgraph.txt",
        "content": (
            "LangGraph is a library for building stateful multi-agent applications as "
            "directed graphs. It models agents as nodes and control flow as edges in a "
            "state graph, where a shared state object is passed between nodes and "
            "updated by each one. LangGraph supports conditional edges that route "
            "execution based on current state, cycles that enable iterative refinement "
            "loops, and checkpointing for resumable long-running workflows. A common "
            "pattern is a planner-researcher-writer-critic loop where a critic node "
            "inspects a draft and conditionally routes it back to the writer for "
            "revision until quality criteria are met or an iteration cap is reached."
        ),
    },
    {
        "id": "doc_fastapi",
        "source": EVAL_SOURCE_PREFIX + "fastapi.txt",
        "content": (
            "FastAPI is a Python web framework for building REST APIs with automatic "
            "OpenAPI documentation. It uses Python type hints and Pydantic models for "
            "request validation and serialization, and it generates interactive docs "
            "from the same declarations. FastAPI runs on ASGI servers such as Uvicorn, "
            "supports asynchronous request handlers natively, and validates request "
            "bodies before application code runs, returning structured 422 errors for "
            "invalid payloads."
        ),
    },
    {
        "id": "doc_docker",
        "source": EVAL_SOURCE_PREFIX + "docker.txt",
        "content": (
            "Docker is a containerization platform that packages an application with "
            "its dependencies into a portable image that runs identically across "
            "machines. Docker Compose orchestrates multi-container applications using "
            "a declarative YAML file defining services, networks, and volumes. A "
            "typical web stack defines separate services for the application and its "
            "database, with named volumes persisting database files across container "
            "restarts and depends-on ordering controlling startup sequence."
        ),
    },
    {
        "id": "doc_cicd",
        "source": EVAL_SOURCE_PREFIX + "cicd.txt",
        "content": (
            "Continuous integration runs automated tests on every commit before code "
            "reaches production. GitHub Actions workflows are defined in YAML files "
            "under .github/workflows, with jobs that can run test suites, build Docker "
            "images, push them to registries such as AWS ECR, and deploy to cloud "
            "servers such as EC2 over SSH. Jobs run sequentially when configured with "
            "dependency needs, so a failing test stage blocks the build and deploy "
            "stages from ever running, keeping broken code out of production."
        ),
    },
    {
        "id": "doc_embeddings",
        "source": EVAL_SOURCE_PREFIX + "embeddings.txt",
        "content": (
            "Text embeddings are dense numerical vector representations of text that "
            "capture semantic meaning: similar texts map to nearby points in vector "
            "space. Embedding models such as Amazon Titan produce fixed-dimensionality "
            "vectors, for example 1536 dimensions, and similarity between texts is "
            "measured with metrics such as cosine similarity, which compares vector "
            "orientation rather than magnitude. Retrieval systems embed documents and "
            "queries with the same model so that similarity in vector space reflects "
            "topical relevance."
        ),
    },
    {
        "id": "doc_bedrock",
        "source": EVAL_SOURCE_PREFIX + "bedrock.txt",
        "content": (
            "Amazon Bedrock is a managed AWS service offering API access to foundation "
            "models from multiple providers through a single InvokeModel API. It "
            "provides Anthropic Claude models for text generation and reasoning, and "
            "Amazon Titan models for embedding generation. Applications authenticate "
            "with IAM credentials scoped to bedrock permissions, and per-request usage "
            "is billed per thousand input and output tokens at model-specific list "
            "prices."
        ),
    },
    {
        "id": "doc_deepfake",
        "source": EVAL_SOURCE_PREFIX + "deepfake.txt",
        "content": (
            "Audio deepfakes use neural voice synthesis and voice conversion to clone "
            "a speaker's voice from short samples. Detection systems analyze spectral "
            "artifacts, prosody, breathing patterns, and phase inconsistencies that "
            "synthesis models leave behind. Real-time detection systems stream audio "
            "frames over WebSocket connections to a classifier service, which scores "
            "each frame and flags suspicious segments with low added latency."
        ),
    },
    {
        "id": "doc_websocket",
        "source": EVAL_SOURCE_PREFIX + "websocket.txt",
        "content": (
            "The WebSocket protocol provides full-duplex, persistent communication "
            "over a single TCP connection, upgraded from an initial HTTP handshake. "
            "Unlike HTTP's request-response model, where the client must poll for "
            "updates, a WebSocket server can push data to the client the instant it is "
            "available. This makes WebSockets the standard transport for live audio "
            "streaming, chat, and other latency-sensitive real-time applications."
        ),
    },
]

VECTOR_TOOL = "vector_search_tool"
WEB_TOOL = "web_search_tool"

QUESTIONS = [
    # Knowledge-base answerable: expect vector retrieval to hit the labeled doc.
    {"id": 1,  "question": "What is Retrieval-Augmented Generation?", "expected_doc": "doc_rag", "expected_tools": [VECTOR_TOOL]},
    {"id": 2,  "question": "How does pgvector store vectors inside PostgreSQL?", "expected_doc": "doc_pgvector", "expected_tools": [VECTOR_TOOL]},
    {"id": 3,  "question": "How does LangGraph route execution between agents?", "expected_doc": "doc_langgraph", "expected_tools": [VECTOR_TOOL]},
    {"id": 4,  "question": "How does FastAPI validate request bodies?", "expected_doc": "doc_fastapi", "expected_tools": [VECTOR_TOOL]},
    {"id": 5,  "question": "What does Docker Compose orchestrate?", "expected_doc": "doc_docker", "expected_tools": [VECTOR_TOOL]},
    {"id": 6,  "question": "How do GitHub Actions pipelines deploy Docker images to AWS?", "expected_doc": "doc_cicd", "expected_tools": [VECTOR_TOOL]},
    {"id": 7,  "question": "What dimensionality do Amazon Titan text embeddings have?", "expected_doc": "doc_embeddings", "expected_tools": [VECTOR_TOOL]},
    {"id": 8,  "question": "Which foundation models are available through Amazon Bedrock?", "expected_doc": "doc_bedrock", "expected_tools": [VECTOR_TOOL]},
    {"id": 9,  "question": "How do audio deepfake detection systems work?", "expected_doc": "doc_deepfake", "expected_tools": [VECTOR_TOOL]},
    {"id": 10, "question": "How does the WebSocket protocol differ from HTTP request-response?", "expected_doc": "doc_websocket", "expected_tools": [VECTOR_TOOL]},
    {"id": 11, "question": "What are the three stages of a RAG pipeline?", "expected_doc": "doc_rag", "expected_tools": [VECTOR_TOOL]},
    {"id": 12, "question": "Which index types does pgvector support?", "expected_doc": "doc_pgvector", "expected_tools": [VECTOR_TOOL]},
    # Current-events questions: the knowledge base cannot answer these.
    {"id": 13, "question": "What is the latest stable version of Python?", "expected_doc": None, "expected_tools": [WEB_TOOL]},
    {"id": 14, "question": "Who is the current CEO of Anthropic?", "expected_doc": None, "expected_tools": [WEB_TOOL]},
    {"id": 15, "question": "What has AWS announced at their most recent re:Invent?", "expected_doc": None, "expected_tools": [WEB_TOOL]},
    # Comparative questions: need KB context plus current web information.
    {"id": 16, "question": "How does pgvector compare to dedicated vector databases like Pinecone?", "expected_doc": "doc_pgvector", "expected_tools": [VECTOR_TOOL, WEB_TOOL]},
    {"id": 17, "question": "What are the latest best practices for building RAG systems?", "expected_doc": "doc_rag", "expected_tools": [VECTOR_TOOL, WEB_TOOL]},
    {"id": 18, "question": "How does LangGraph compare to other multi-agent frameworks available today?", "expected_doc": "doc_langgraph", "expected_tools": [VECTOR_TOOL, WEB_TOOL]},
]


def validate() -> list:
    """Check dataset integrity; returns list of error strings (empty = valid)."""
    errors = []
    doc_ids = {d["id"] for d in DOCUMENTS}
    valid_tools = {VECTOR_TOOL, WEB_TOOL}
    if len(QUESTIONS) < 15:
        errors.append(f"expected >= 15 questions, found {len(QUESTIONS)}")
    for d in DOCUMENTS:
        if not d["content"].strip():
            errors.append(f"document {d['id']} has empty content")
        if not d["source"].startswith(EVAL_SOURCE_PREFIX):
            errors.append(f"document {d['id']} source must start with {EVAL_SOURCE_PREFIX}")
    for q in QUESTIONS:
        if q["expected_doc"] is not None and q["expected_doc"] not in doc_ids:
            errors.append(f"question {q['id']} references unknown doc {q['expected_doc']}")
        bad = set(q["expected_tools"]) - valid_tools
        if bad:
            errors.append(f"question {q['id']} has unknown tools {bad}")
        if not q["question"].strip():
            errors.append(f"question {q['id']} is empty")
    return errors
