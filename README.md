# AI Tools Platform — Microservices Architecture

An LLM-powered microservices system: an API Gateway sitting in front of four
independent FastAPI services (prompt optimization, RAG, summarization, code
generation), backed by Redis for caching and rate limiting.

```
                         ┌──────────────────────┐
                         │      API Gateway      │  :8080
                         │  (rate limit, log,     │
                         │   route, aggregate     │
                         │   health, /metrics)    │
                         └───────────┬────────────┘
                 ┌───────────┬───────┼───────┬───────────┐
                 ▼           ▼       ▼       ▼           ▼
          prompt-opt      rag    summariz. codegen     Redis
           (:8000)      (:8000)   (:8000)  (:8000)    (:6379)
              │             │        │        │           ▲
              └─────────────┴────────┴────────┴───────────┘
                     each service reads/writes its own cache keys
```

## 1. Why this architecture

- **Microservices, not a monolith** — each capability (prompt optimization,
  retrieval, summarization, codegen) is its own deployable unit with its own
  Dockerfile and dependencies. You can scale, redeploy, or rewrite the RAG
  service without touching the others.
- **API Gateway pattern** — clients never talk to services directly. The
  gateway is the single entry point that handles cross-cutting concerns
  (rate limiting, auth, logging, retries) so the services stay simple.
- **Redis for caching** — identical requests (same text, same params) are
  served from cache instead of re-calling the LLM, cutting cost and latency.
- **Redis for rate limiting** — a fixed-window counter per client IP, stored
  centrally, so rate limits hold even if you run multiple gateway replicas.
- **Structured JSON logs + Prometheus `/metrics`** on every service, so this
  is observable in production, not just "works on my machine."

## 2. Project layout

```
ai-tools-platform/
├── docker-compose.yml
├── .env.example
├── gateway/                     # API Gateway (FastAPI)
│   ├── Dockerfile
│   ├── requirements.txt
│   └── main.py
├── services/
│   ├── prompt_optimization/     # rewrites prompts using prompt-engineering best practices
│   ├── rag/                     # TF-IDF retrieval + LLM answer generation
│   ├── summarization/           # text summarization with 3 style modes
│   └── codegen/                 # spec -> code (+ optional tests)
└── monitoring/
    └── prometheus.yml           # optional scrape config
```

## 3. Running it

```bash
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY=sk-ant-...

docker compose up --build
```

Gateway will be live at `http://localhost:8080`.

### Try it

```bash
# Summarize
curl -X POST http://localhost:8080/api/v1/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "Long article text here...", "max_words": 80, "style": "bullet"}'

# Optimize a prompt
curl -X POST http://localhost:8080/api/v1/prompt-optimize \
  -H "Content-Type: application/json" \
  -d '{"raw_prompt": "write me a blog post", "goal": "SEO-friendly technical blog post"}'

# RAG: ingest a document, then query it
curl -X POST http://localhost:8080/api/v1/rag/documents \
  -H "Content-Type: application/json" \
  -d '{"id": "doc1", "text": "Redis is an in-memory data store used for caching and rate limiting."}'

curl -X POST http://localhost:8080/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is Redis used for?"}'

# Code generation
curl -X POST http://localhost:8080/api/v1/codegen \
  -H "Content-Type: application/json" \
  -d '{"spec": "a function that reverses a linked list", "language": "python", "include_tests": true}'

# Aggregate health check across all services
curl http://localhost:8080/health

# Prometheus metrics
curl http://localhost:8080/metrics
```

## 4. Rate limiting

The gateway enforces a **fixed-window limit per client IP** (default: 60
requests/minute, configurable via `RATE_LIMIT_PER_MINUTE` in `.env`). When
exceeded, it returns `429` with a `Retry-After: 60` header. The counter lives
in Redis (`ratelimit:{ip}:{window}`), so it's correct even across multiple
gateway instances.

For production you'd likely add: per-API-key limits (not just per-IP),
tiered limits (free vs paid), and a token-bucket algorithm for smoother
bursts instead of fixed windows.

## 5. Caching strategy

Each downstream service hashes its request payload (`sha256`) into a Redis
key and caches the LLM response for `CACHE_TTL_SECONDS` (default 3600s).
Identical requests — same text, same style, same params — return instantly
from cache instead of hitting the LLM again. This is the single biggest
cost-and-latency lever in an LLM-backed API.

## 6. Logging & monitoring

- Every service emits structured JSON logs (`request_id`, `path`, `status`,
  `duration_ms`) via a logging middleware — easy to ship into ELK/Datadog/
  CloudWatch.
- A single `X-Request-ID` is generated at the gateway and forwarded to
  whichever service handles the request, so you can trace one request across
  service boundaries in your logs.
- `prometheus-fastapi-instrumentator` auto-exposes a `/metrics` endpoint on
  every service (request counts, latencies, status codes). Point the
  provided `monitoring/prometheus.yml` at them, or just `docker run` a
  Prometheus container using that config.
- `/health` on each service checks its own Redis connection; the gateway's
  `/health` aggregates all four downstream checks into one call — useful for
  a load balancer or uptime monitor.

## 7. Extending this for production

| Area | This demo | Production upgrade |
|---|---|---|
| RAG retrieval | in-memory TF-IDF | pgvector / Pinecone / Weaviate with real embeddings |
| Rate limiting | per-IP fixed window | per-API-key, token bucket, tiered plans |
| Auth | none | API keys or JWT validated at the gateway |
| Service discovery | env-var URLs | Consul / Kubernetes DNS / service mesh |
| Scaling | single instance per service | `docker compose up --scale codegen=3`, or Kubernetes HPA |
| Secrets | `.env` file | Vault / AWS Secrets Manager / K8s secrets |
| Retries | none | circuit breaker (e.g. `tenacity`) around `httpx` calls in the gateway |

## 8. What this demonstrates (if this is for a portfolio/interview)

- **Microservices architecture**: independently deployable, independently
  scalable services with clear boundaries.
- **API orchestration**: a gateway that routes, aggregates health, and
  shields clients from service topology.
- **Load handling**: Redis-backed caching (avoid redundant LLM calls) and
  rate limiting (protect services and your LLM API budget from abuse).
- **Operability**: structured logging with request tracing, Prometheus
  metrics, and per-service health checks — the things that separate a demo
  from something you could actually run in production.
