import json
import logging
import os
import time
import uuid

import httpx
import redis
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel

logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","service":"gateway","msg":%(message)s}',
)
logger = logging.getLogger("gateway")

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))

SERVICES = {
    "prompt-optimization": {"base_url": os.getenv("PROMPT_OPT_URL", "http://localhost:8001"), "path": "/optimize"},
    "rag-query": {"base_url": os.getenv("RAG_URL", "http://localhost:8002"), "path": "/query"},
    "rag-ingest": {"base_url": os.getenv("RAG_URL", "http://localhost:8002"), "path": "/documents"},
    "summarize": {"base_url": os.getenv("SUMMARIZATION_URL", "http://localhost:8003"), "path": "/summarize"},
    "codegen": {"base_url": os.getenv("CODEGEN_URL", "http://localhost:8004"), "path": "/generate"},
}

r = redis.Redis.from_url(REDIS_URL, decode_responses=True)

app = FastAPI(title="AI Tools Platform — API Gateway", version="1.0.0")
Instrumentator().instrument(app).expose(app)  # GET /metrics for Prometheus


# --------------------------------------------------------------------------
# Rate limiting: fixed-window counter per client IP, stored in Redis so it
# works correctly even with multiple gateway replicas behind a load balancer.
# --------------------------------------------------------------------------
def check_rate_limit(client_ip: str) -> tuple[bool, int]:
    window = int(time.time() // 60)  # 1-minute windows
    key = f"ratelimit:{client_ip}:{window}"
    current = r.incr(key)
    if current == 1:
        r.expire(key, 60)
    remaining = max(0, RATE_LIMIT_PER_MINUTE - current)
    return current <= RATE_LIMIT_PER_MINUTE, remaining


@app.middleware("http")
async def rate_limit_and_logging_middleware(request: Request, call_next):
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    client_ip = request.client.host if request.client else "unknown"
    start = time.time()

    if request.url.path not in ("/health", "/metrics"):
        allowed, remaining = check_rate_limit(client_ip)
        if not allowed:
            logger.warning(json.dumps({
                "request_id": rid, "client_ip": client_ip, "event": "rate_limited",
            }))
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Try again shortly.", "request_id": rid},
                headers={"Retry-After": "60", "X-Request-ID": rid},
            )

    response = await call_next(request)
    duration_ms = round((time.time() - start) * 1000, 2)
    response.headers["X-Request-ID"] = rid
    logger.info(json.dumps({
        "request_id": rid,
        "client_ip": client_ip,
        "path": request.url.path,
        "method": request.method,
        "status": response.status_code,
        "duration_ms": duration_ms,
    }))
    return response


async def forward(service_key: str, payload: dict, rid: str) -> dict:
    service = SERVICES[service_key]
    url = f"{service['base_url']}{service['path']}"
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            resp = await client.post(url, json=payload, headers={"X-Request-ID": rid})
        except httpx.ConnectError:
            raise HTTPException(status_code=503, detail=f"'{service_key}' service is unavailable")
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail=f"'{service_key}' service timed out")

    if resp.status_code >= 400:
        raise HTTPException(status_code=resp.status_code, detail=resp.json().get("detail", resp.text))
    return resp.json()


# ---------------------------------- Schemas --------------------------------
class PromptOptimizeIn(BaseModel):
    raw_prompt: str
    goal: str = "general quality improvement"


class SummarizeIn(BaseModel):
    text: str
    max_words: int = 120
    style: str = "concise"


class RagIngestIn(BaseModel):
    id: str
    text: str
    metadata: dict = {}


class RagQueryIn(BaseModel):
    query: str
    top_k: int = 3


class CodegenIn(BaseModel):
    spec: str
    language: str = "python"
    include_tests: bool = False


# ---------------------------------- Routes ----------------------------------
@app.get("/health")
async def health(request: Request):
    """Aggregate health check across all downstream services."""
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    results = {}
    async with httpx.AsyncClient(timeout=5.0) as client:
        for name, cfg in {
            "prompt-optimization": os.getenv("PROMPT_OPT_URL", ""),
            "rag": os.getenv("RAG_URL", ""),
            "summarization": os.getenv("SUMMARIZATION_URL", ""),
            "codegen": os.getenv("CODEGEN_URL", ""),
        }.items():
            if not cfg:
                results[name] = "unconfigured"
                continue
            try:
                resp = await client.get(f"{cfg}/health")
                results[name] = "ok" if resp.status_code == 200 else "degraded"
            except Exception:
                results[name] = "unreachable"

    try:
        r.ping()
        results["redis"] = "ok"
    except Exception:
        results["redis"] = "unreachable"

    overall = "ok" if all(v == "ok" for v in results.values()) else "degraded"
    return {"status": overall, "services": results, "request_id": rid}


@app.post("/api/v1/prompt-optimize")
async def prompt_optimize(body: PromptOptimizeIn, request: Request):
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    return await forward("prompt-optimization", body.model_dump(), rid)


@app.post("/api/v1/summarize")
async def summarize(body: SummarizeIn, request: Request):
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    return await forward("summarize", body.model_dump(), rid)


@app.post("/api/v1/rag/documents")
async def rag_ingest(body: RagIngestIn, request: Request):
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    return await forward("rag-ingest", body.model_dump(), rid)


@app.post("/api/v1/rag/query")
async def rag_query(body: RagQueryIn, request: Request):
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    return await forward("rag-query", body.model_dump(), rid)


@app.post("/api/v1/codegen")
async def codegen(body: CodegenIn, request: Request):
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    return await forward("codegen", body.model_dump(), rid)
