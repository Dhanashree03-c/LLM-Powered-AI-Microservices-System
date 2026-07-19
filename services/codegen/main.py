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
    format='{"time":"%(asctime)s","level":"%(levelname)s","service":"codegen","msg":%(message)s}',
)
logger = logging.getLogger("codegen")

MODEL_NAME = os.getenv("MODEL_NAME", "claude-sonnet-5")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
cache = redis.Redis.from_url(REDIS_URL, decode_responses=True)

app = FastAPI(title="Code Generation Service", version="1.0.0")
Instrumentator().instrument(app).expose(app)


class GenerateRequest(BaseModel):
    spec: str = Field(..., min_length=1, description="What the code should do")
    language: str = Field("python", description="Target programming language")
    include_tests: bool = Field(False, description="Also generate unit tests")


class GenerateResponse(BaseModel):
    code: str
    tests: str | None
    cached: bool
    request_id: str


def cache_key(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True)
    return "codegen:" + hashlib.sha256(raw.encode()).hexdigest()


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
    return {"status": "ok" if redis_ok else "degraded", "service": "codegen", "redis": redis_ok}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest, request: Request):
    rid = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    key = cache_key(req.model_dump())

    cached_value = cache.get(key)
    if cached_value:
        data = json.loads(cached_value)
        return GenerateResponse(**data, cached=True, request_id=rid)

    test_clause = " Also provide a separate block of unit tests." if req.include_tests else ""
    prompt = (
        f"Write {req.language} code that satisfies this specification:\n{req.spec}\n\n"
        f"Return ONLY code, no explanations.{test_clause} "
        "If tests are requested, separate the implementation and tests with the line "
        "'---TESTS---' so they can be parsed programmatically."
    )

    message = client.messages.create(
        model=MODEL_NAME,
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )
    raw_text = "".join(block.text for block in message.content if block.type == "text")

    code, tests = raw_text, None
    if req.include_tests and "---TESTS---" in raw_text:
        code, tests = raw_text.split("---TESTS---", 1)
        code, tests = code.strip(), tests.strip()

    result = {"code": code.strip(), "tests": tests}
    cache.setex(key, CACHE_TTL_SECONDS, json.dumps(result))
    return GenerateResponse(**result, cached=False, request_id=rid)
