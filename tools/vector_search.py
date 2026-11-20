"""Vector search tool using pgvector on RDS."""
import os
from typing import List, Dict
from dotenv import load_dotenv
from sqlalchemy import text
from database.connection import SessionLocal

load_dotenv()
MOCK_MODE = os.getenv("MOCK_MODE", "false").lower() == "true"


def get_embeddings():
    """Initialize Bedrock Titan embeddings, or return mock in MOCK_MODE."""
    if MOCK_MODE:
        return None
    from langchain_aws import BedrockEmbeddings
    return BedrockEmbeddings(
        model_id=os.getenv("EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v1"),
        region_name=os.getenv("AWS_REGION", "us-east-1")
    )


def _mock_embedding(text: str) -> list:
    """Generate a fake 1536-dim embedding based on text hash."""
    import hashlib
    h = hashlib.md5(text.encode()).hexdigest()
    # Create deterministic pseudo-embedding of 1536 dimensions
    base = [float(int(h[i:i+2], 16)) / 255.0 for i in range(0, 32, 2)]  # 16 values
    return base * 96  # 16 * 96 = 1536


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks on word boundaries.

    Chunks never exceed chunk_size characters and consecutive chunks
    share roughly chunk_overlap characters of trailing/leading context.
    """
    text = text.strip()
    if not text:
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if len(text) <= chunk_size:
        return [text]

    words = text.split()
    chunks = []
    current: List[str] = []
    current_len = 0

    for word in words:
        word_len = len(word) + (1 if current else 0)
        if current and current_len + word_len > chunk_size:
            chunks.append(" ".join(current))
            # Carry over a trailing window as leading context for the next chunk.
            overlap_words: List[str] = []
            overlap_len = 0
            for w in reversed(current):
                wl = len(w) + (1 if overlap_words else 0)
                if overlap_len + wl > chunk_overlap:
                    break
                overlap_words.insert(0, w)
                overlap_len += wl
            current = overlap_words
            current_len = overlap_len
        current.append(word)
        current_len += word_len

    if current:
        chunks.append(" ".join(current))
    return chunks


def add_document_chunks(chunks: List[str], source: str = None) -> int:
    """Embed and store a list of text chunks; returns the number stored.

    Embeds each chunk separately and inserts one row per chunk, so a
    long document is retrieved at chunk granularity.
    """
    embeddings = None if MOCK_MODE else get_embeddings()
    db = SessionLocal()
    stored = 0
    try:
        for chunk in chunks:
            embedding = _mock_embedding(chunk) if MOCK_MODE else embeddings.embed_query(chunk)
            db.execute(
                text("INSERT INTO documents (id, content, source, embedding) VALUES (gen_random_uuid(), :content, :source, CAST(:embedding AS vector))"),
                {"content": chunk, "source": source, "embedding": embedding}
            )
            stored += 1
        db.commit()
        return stored
    finally:
        db.close()


def add_document(content: str, source: str = None) -> str:
    """Add a document to the vector database."""
    db = SessionLocal()
    try:
        if MOCK_MODE:
            embedding = _mock_embedding(content)
        else:
            embeddings = get_embeddings()
            embedding = embeddings.embed_query(content)

        db.execute(
            text("INSERT INTO documents (id, content, source, embedding) VALUES (gen_random_uuid(), :content, :source, CAST(:embedding AS vector))"),
            {"content": content, "source": source, "embedding": embedding}
        )
        db.commit()
        return "Document added"
    finally:
        db.close()


def search_similar(query: str, k: int = 5) -> List[Dict[str, str]]:
    """Search for documents similar to the query."""
    db = SessionLocal()
    try:
        if MOCK_MODE:
            query_embedding = _mock_embedding(query)
        else:
            embeddings = get_embeddings()
            query_embedding = embeddings.embed_query(query)

        results = db.execute(
            text("""
                SELECT content, source, embedding <=> CAST(:embedding AS vector) AS distance
                FROM documents
                ORDER BY distance
                LIMIT :k
            """),
            {"embedding": query_embedding, "k": k}
        ).fetchall()

        return [
            {"content": r[0], "source": r[1] or "unknown", "distance": float(r[2])}
            for r in results
        ]
    finally:
        db.close()
