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

logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","service":"prompt-optimization","msg":%(message)s}',
)
logger = logging.getLogger("prompt-optimization")

MODEL_NAME = os.getenv("MODEL_NAME", "claude-sonnet-5")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
cache = redis.Redis.from_url(REDIS_URL, decode_responses=True)

app = FastAPI(title="Prompt Optimization Service", version="1.0.0")
Instrumentator().instrument(app).expose(app)

META_PROMPT = """You are a prompt engineering expert. Rewrite the user's raw prompt \
to be clearer, more specific, and more likely to produce a high-quality LLM response.

Apply these techniques where relevant: explicit task framing, role assignment, \
output format constraints, step-by-step reasoning instructions, and concrete examples.

Goal for this prompt: {goal}

Raw prompt:
---
{raw_prompt}
---

Respond ONLY with valid JSON, no markdown fences, no preamble, in this exact shape:
{{"optimized_prompt": "...", "changes_made": ["...", "..."], "rationale": "..."}}
"""


class OptimizeRequest(BaseModel):
    raw_prompt: str = Field(..., min_length=1)
    goal: str = Field("general quality improvement", description="What the prompt is trying to achieve")


class OptimizeResponse(BaseModel):
    optimized_prompt: str
    changes_made: list[str]
    rationale: str
    cached: bool
    request_id: str


def cache_key(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True)
    return "promptopt:" + hashlib.sha256(raw.encode()).hexdigest()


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
    return {"status": "ok" if redis_ok else "degraded", "service": "prompt-optimization", "redis": redis_ok}


@app.post("/optimize", response_model=OptimizeResponse)
def optimize(req: OptimizeRequest, request: Request):
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    key = cache_key(req.model_dump())

    cached_value = cache.get(key)
    if cached_value:
        data = json.loads(cached_value)
        return OptimizeResponse(**data, cached=True, request_id=rid)

    prompt = META_PROMPT.format(goal=req.goal, raw_prompt=req.raw_prompt)
    message = client.messages.create(
        model=MODEL_NAME,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    raw_text = "".join(block.text for block in message.content if block.type == "text")

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        # Fallback if the model wraps output in fences despite instructions
        cleaned = raw_text.strip().strip("`").replace("json\n", "", 1)
        parsed = json.loads(cleaned)

    cache.setex(key, CACHE_TTL_SECONDS, json.dumps(parsed))
    return OptimizeResponse(**parsed, cached=False, request_id=rid)
