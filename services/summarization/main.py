import hashlib
import json
import logging
import os
import time
import uuid

import redis
from anthropic import Anthropic
from fastapi import FastAPI, Request
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

# ---------- Structured logging ----------
logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","service":"summarization","msg":%(message)s}',
)
logger = logging.getLogger("summarization")

# ---------- Config ----------
MODEL_NAME = os.getenv("MODEL_NAME", "claude-sonnet-5")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
cache = redis.Redis.from_url(REDIS_URL, decode_responses=True)

app = FastAPI(title="Summarization Service", version="1.0.0")
Instrumentator().instrument(app).expose(app)  # exposes /metrics for Prometheus


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to summarize")
    max_words: int = Field(120, ge=20, le=1000)
    style: str = Field("concise", description="concise | bullet | executive")


class SummarizeResponse(BaseModel):
    summary: str
    cached: bool
    request_id: str


def cache_key(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True)
    return "summary:" + hashlib.sha256(raw.encode()).hexdigest()


@app.middleware("http")
async def request_logger(request: Request, call_next):
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    start = time.time()
    response = await call_next(request)
    duration_ms = round((time.time() - start) * 1000, 2)
    response.headers["X-Request-ID"] = rid
    logger.info(json.dumps({
        "request_id": rid,
        "path": request.url.path,
        "method": request.method,
        "status": response.status_code,
        "duration_ms": duration_ms,
    }))
    return response


@app.get("/health")
def health():
    try:
        cache.ping()
        redis_ok = True
    except Exception:
        redis_ok = False
    return {"status": "ok" if redis_ok else "degraded", "service": "summarization", "redis": redis_ok}


@app.post("/summarize", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest, request: Request):
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    key = cache_key(req.model_dump())

    cached_value = cache.get(key)
    if cached_value:
        logger.info(json.dumps({"request_id": rid, "cache": "hit"}))
        return SummarizeResponse(summary=cached_value, cached=True, request_id=rid)

    style_instructions = {
        "concise": "Write a concise summary in flowing prose.",
        "bullet": "Write the summary as clear bullet points.",
        "executive": "Write an executive summary suitable for leadership, highlighting decisions and risks.",
    }.get(req.style, "Write a concise summary.")

    prompt = (
        f"{style_instructions}\n"
        f"Keep it to roughly {req.max_words} words.\n\n"
        f"Text to summarize:\n{req.text}"
    )

    message = client.messages.create(
        model=MODEL_NAME,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    summary = "".join(block.text for block in message.content if block.type == "text")

    cache.setex(key, CACHE_TTL_SECONDS, summary)
    logger.info(json.dumps({"request_id": rid, "cache": "miss"}))
    return SummarizeResponse(summary=summary, cached=False, request_id=rid)
