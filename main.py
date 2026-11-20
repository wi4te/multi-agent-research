"""
Main FastAPI application for Multi-Agent Research Assistant.
"""
import time
from fastapi import FastAPI, HTTPException
from fastapi import Query
from pydantic import BaseModel
from contextlib import asynccontextmanager
import logging

from graph.workflow import create_research_workflow
from database.connection import init_db
from tools.vector_search import search_similar, chunk_text, add_document_chunks
from monitoring.usage import log_request

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize workflow on startup
workflow = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database and workflow on startup."""
    global workflow
    logger.info("Starting up...")
    init_db()
    workflow = create_research_workflow()
    logger.info("Workflow ready")
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="Multi-Agent Research Assistant",
    description="AI system using LangGraph for collaborative research",
    version="0.1.0",
    lifespan=lifespan
)


class QuestionRequest(BaseModel):
    question: str
    max_iterations: int = 2


class DocumentRequest(BaseModel):
    content: str
    source: str = None
    chunk_size: int = 1000
    chunk_overlap: int = 200


class ResearchResponse(BaseModel):
    question: str
    plan: list
    research_findings: str
    draft_answer: str
    final_answer: str
    iterations: int
    status: str


@app.get("/")
def root():
    return {
        "service": "Multi-Agent Research Assistant",
        "status": "running",
        "agents": ["planner", "researcher", "writer", "critic"]
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/research", response_model=ResearchResponse)
def research(request: QuestionRequest):
    """
    Run the multi-agent research workflow on a question.
    """
    if not workflow:
        raise HTTPException(status_code=503, detail="Workflow not initialized")

    try:
        start = time.perf_counter()
        result = workflow.invoke({
            "question": request.question,
            "plan": [],
            "research_findings": "",
            "draft_answer": "",
            "critique": "",
            "final_answer": "",
            "iterations": 0,
            "max_iterations": request.max_iterations,
            "usage": {"input_tokens": 0, "output_tokens": 0}
        })
        latency_ms = (time.perf_counter() - start) * 1000
        log_request(request.question, result.get("usage", {}), latency_ms)
        
        return ResearchResponse(
            question=result["question"],
            plan=result["plan"],
            research_findings=result["research_findings"],
            draft_answer=result["draft_answer"],
            final_answer=result["final_answer"],
            iterations=result["iterations"],
            status="complete"
        )
    except Exception as e:
        logger.error(f"Research failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/documents")
def add_document_endpoint(request: DocumentRequest):
    """
    Ingest a document: split into overlapping chunks, embed, and store.
    """
    if not request.content.strip():
        raise HTTPException(status_code=400, detail="content must not be empty")
    if request.chunk_overlap >= request.chunk_size:
        raise HTTPException(status_code=400, detail="chunk_overlap must be smaller than chunk_size")

    chunks = chunk_text(request.content, request.chunk_size, request.chunk_overlap)
    stored = add_document_chunks(chunks, request.source)
    return {"status": "ok", "chunks_stored": stored}


@app.get("/search")
def search_endpoint(q: str = Query(..., min_length=1), k: int = Query(5, ge=1, le=50)):
    """
    Search the vector database for documents similar to the query.
    """
    results = search_similar(q, k=k)
    return {"query": q, "results": results}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
