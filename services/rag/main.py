import json
import logging
import os
import time
import uuid
from threading import Lock

import numpy as np
import redis
from anthropic import Anthropic
from fastapi import FastAPI, HTTPException, Request
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","service":"rag","msg":%(message)s}',
)
logger = logging.getLogger("rag")

MODEL_NAME = os.getenv("MODEL_NAME", "claude-sonnet-5")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
cache = redis.Redis.from_url(REDIS_URL, decode_responses=True)

app = FastAPI(title="RAG Service", version="1.0.0")
Instrumentator().instrument(app).expose(app)

# ---------------------------------------------------------------------------
# NOTE: This uses a simple in-memory TF-IDF store to keep the demo dependency
# -light and easy to run. Swap `VectorStore` for pgvector, Pinecone, Weaviate,
# or FAISS-with-embeddings for production semantic search.
# ---------------------------------------------------------------------------


class VectorStore:
    def __init__(self):
        self._docs: list[dict] = []          # [{id, text, metadata}]
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._lock = Lock()

    def add(self, doc_id: str, text: str, metadata: dict | None = None):
        with self._lock:
            self._docs.append({"id": doc_id, "text": text, "metadata": metadata or {}})
            self._reindex()

    def _reindex(self):
        corpus = [d["text"] for d in self._docs]
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(corpus)

    def search(self, query: str, top_k: int = 3):
        with self._lock:
            if not self._docs or self._vectorizer is None:
                return []
            query_vec = self._vectorizer.transform([query])
            scores = cosine_similarity(query_vec, self._matrix)[0]
            ranked_idx = np.argsort(scores)[::-1][:top_k]
            return [
                {**self._docs[i], "score": float(scores[i])}
                for i in ranked_idx if scores[i] > 0
            ]

    def count(self) -> int:
        return len(self._docs)


store = VectorStore()


class IngestRequest(BaseModel):
    id: str = Field(..., description="Unique document id")
    text: str = Field(..., min_length=1)
    metadata: dict = Field(default_factory=dict)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(3, ge=1, le=10)


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    request_id: str


@app.middleware("http")
async def request_logger(request: Request, call_next):
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    start = time.time()
    response = await call_next(request)
    duration_ms = round((time.time() - start) * 1000, 2)
    response.headers["X-Request-ID"] = rid
    logger.info(json.dumps({
        "request_id": rid, "path": request.url.path,
        "status": response.status_code, "duration_ms": duration_ms,
    }))
    return response


@app.get("/health")
def health():
    try:
        cache.ping()
        redis_ok = True
    except Exception:
        redis_ok = False
    return {"status": "ok" if redis_ok else "degraded", "service": "rag",
            "redis": redis_ok, "documents_indexed": store.count()}


@app.post("/documents")
def ingest(req: IngestRequest):
    store.add(req.id, req.text, req.metadata)
    return {"status": "indexed", "id": req.id, "total_documents": store.count()}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, request: Request):
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))

    if store.count() == 0:
        raise HTTPException(status_code=400, detail="No documents ingested yet. POST to /documents first.")

    hits = store.search(req.query, top_k=req.top_k)
    if not hits:
        return QueryResponse(
            answer="No relevant documents were found for this query.",
            sources=[], request_id=rid,
        )

    context = "\n\n".join(f"[{h['id']}] {h['text']}" for h in hits)
    prompt = (
        "Answer the question using ONLY the context below. If the answer isn't in the "
        "context, say so explicitly. Cite document ids you used in square brackets.\n\n"
        f"Context:\n{context}\n\nQuestion: {req.query}"
    )

    message = client.messages.create(
        model=MODEL_NAME,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = "".join(block.text for block in message.content if block.type == "text")

    sources = [{"id": h["id"], "score": round(h["score"], 4), "metadata": h["metadata"]} for h in hits]
    return QueryResponse(answer=answer, sources=sources, request_id=rid)
