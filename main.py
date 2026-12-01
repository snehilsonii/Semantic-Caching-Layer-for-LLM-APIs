"""
FastAPI microservice: a semantic cache sitting in front of an LLM.

Flow for POST /v1/generate:
  1. Normalize + hash the prompt -> check the exact-match cache.
     Hit  -> return immediately, zero embedding/LLM cost.
  2. Miss -> embed the prompt, search the semantic cache for a
     similar-enough previous prompt (cosine distance under threshold).
     Hit  -> return the cached response, zero LLM cost, but note we
     still paid for one embedding call.
  3. Miss on both -> call the LLM (the expensive path), then store
     the result in BOTH caches so future identical AND future similar
     prompts are served from cache next time.

Run locally with:
    uvicorn app.main:app --host 0.0.0.0 --port 8000

Behind a load balancer, run multiple replicas; all cache state lives
in Redis, so replicas are stateless and interchangeable.
"""
from __future__ import annotations

import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from redis import Redis
from redis.exceptions import RedisError
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.config import Settings, get_settings
from app.embeddings import EmbeddingModel, cache_key_for
from app.exact_cache import ExactMatchCache
from app.llm_client import LLMClient
from app.schemas import ErrorResponse, GenerateRequest, GenerateResponse, HealthResponse
from app.semantic_cache import SemanticCache

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------


def configure_logging(settings: Settings) -> None:
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=settings.log_level)
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer()
            if settings.log_json
            else structlog.dev.ConsoleRenderer(),
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
    )


logger = structlog.get_logger()


# --------------------------------------------------------------------------
# App state
# --------------------------------------------------------------------------


class AppState:
    redis_client: Redis
    embedding_model: EmbeddingModel
    exact_cache: ExactMatchCache
    semantic_cache: SemanticCache
    llm_client: LLMClient


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings)
    logger.info("service_starting", environment=settings.environment)

    if settings.environment == "production" and not settings.api_key:
        raise RuntimeError("APP_API_KEY must be set in production")

    state = AppState()

    state.redis_client = Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        password=settings.redis_password,
        ssl=settings.redis_ssl,
        decode_responses=False,
        socket_timeout=settings.redis_socket_timeout_s,
        socket_connect_timeout=settings.redis_socket_timeout_s,
        max_connections=settings.redis_max_connections,
    )
    try:
        state.redis_client.ping()
    except RedisError as exc:
        logger.error("redis_connection_failed_at_startup", error=str(exc))
        raise

    state.embedding_model = EmbeddingModel(settings.embedding_model_name)
    state.embedding_model.load()

    state.exact_cache = ExactMatchCache(
        redis_client=state.redis_client,
        key_prefix=settings.exact_cache_key_prefix,
        ttl_seconds=settings.exact_cache_ttl_seconds,
    )

    state.semantic_cache = SemanticCache(
        redis_client=state.redis_client,
        embedding_model=state.embedding_model,
        index_name=settings.semantic_index_name,
        key_prefix=settings.semantic_key_prefix,
        embedding_dims=settings.embedding_dims,
        ttl_seconds=settings.semantic_cache_ttl_seconds,
        distance_threshold=settings.similarity_distance_threshold,
        max_entries=settings.semantic_cache_max_entries,
        sliding_ttl=settings.sliding_ttl,
    )
    state.semantic_cache.ensure_ready()

    state.llm_client = LLMClient(
        model=settings.llm_model,
        max_tokens=settings.llm_max_tokens,
        timeout_s=settings.llm_timeout_s,
        api_key=settings.anthropic_api_key,
    )

    app.state.app_state = state
    logger.info("service_ready")

    yield

    logger.info("service_shutting_down")
    state.redis_client.close()


# --------------------------------------------------------------------------
# Rate limiting
# --------------------------------------------------------------------------

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(title="LLM Semantic Cache", version="1.0.0", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


# --------------------------------------------------------------------------
# Middleware: request ID + latency logging
# --------------------------------------------------------------------------


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = str(uuid.uuid4())
    start = time.perf_counter()
    structlog.contextvars.bind_contextvars(request_id=request_id)

    try:
        response = await call_next(request)
    except Exception:
        logger.exception("unhandled_exception", path=request.url.path)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(error="internal_server_error", request_id=request_id).model_dump(),
        )

    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_completed",
        path=request.url.path,
        method=request.method,
        status_code=response.status_code,
        latency_ms=round(elapsed_ms, 2),
    )
    return response


# --------------------------------------------------------------------------
# Auth
# --------------------------------------------------------------------------


def require_api_key(
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> None:
    if settings.api_key is None:
        return
    if x_api_key != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid or missing API key")


def get_app_state(request: Request) -> AppState:
    return request.app.state.app_state


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------


@app.get("/healthz", response_model=HealthResponse, tags=["ops"])
async def healthz(request: Request):
    state: AppState | None = getattr(request.app.state, "app_state", None)
    if state is None:
        return JSONResponse(
            status_code=503,
            content=HealthResponse(
                status="starting", redis_connected=False, model_loaded=False, index_ready=False
            ).model_dump(),
        )

    redis_ok = True
    try:
        state.redis_client.ping()
    except RedisError:
        redis_ok = False

    model_ok = state.embedding_model.is_loaded
    index_ok = state.semantic_cache.is_ready
    healthy = redis_ok and model_ok and index_ok

    body = HealthResponse(
        status="ok" if healthy else "degraded",
        redis_connected=redis_ok,
        model_loaded=model_ok,
        index_ready=index_ok,
    )
    return JSONResponse(status_code=200 if healthy else 503, content=body.model_dump())


@app.post(
    "/v1/generate",
    response_model=GenerateResponse,
    dependencies=[Depends(require_api_key)],
    tags=["cache"],
)
@limiter.limit(lambda: f"{get_settings().rate_limit_per_minute}/minute")
async def generate(request: Request, body: GenerateRequest, state: AppState = Depends(get_app_state)):
    start = time.perf_counter()

    # --- Tier 1: exact match ---
    exact_key = cache_key_for(body.prompt)
    exact_hit = state.exact_cache.get(exact_key)
    if not ExactMatchCache.is_miss(exact_hit):
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info("exact_cache_hit")
        return GenerateResponse(response=exact_hit, cache_tier="exact", latency_ms=round(elapsed_ms, 2))

    # --- Tier 2: semantic match ---
    semantic_hit = state.semantic_cache.lookup(body.prompt)
    if semantic_hit is not None:
        # Backfill the exact-match tier so a repeat of this *exact*
        # string next time skips even the embedding step.
        state.exact_cache.put(exact_key, semantic_hit.response)
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info("semantic_cache_hit", distance=semantic_hit.distance)
        return GenerateResponse(
            response=semantic_hit.response,
            cache_tier="semantic",
            similarity_distance=semantic_hit.distance,
            latency_ms=round(elapsed_ms, 2),
        )

    # --- Miss on both tiers: pay for the real LLM call ---
    logger.info("cache_miss_calling_llm")
    try:
        llm_response = state.llm_client.generate(body.prompt)
    except Exception:
        logger.exception("llm_call_failed")
        raise HTTPException(status_code=502, detail="LLM backend call failed")

    state.exact_cache.put(exact_key, llm_response)
    state.semantic_cache.store(body.prompt, llm_response)

    elapsed_ms = (time.perf_counter() - start) * 1000
    return GenerateResponse(response=llm_response, cache_tier="miss", latency_ms=round(elapsed_ms, 2))


@app.post("/v1/cache/clear", dependencies=[Depends(require_api_key)], tags=["ops"])
async def clear_cache(state: AppState = Depends(get_app_state)):
    exact_deleted = state.exact_cache.clear_all()
    semantic_deleted = state.semantic_cache.clear_all()
    logger.info("cache_cleared", exact=exact_deleted, semantic=semantic_deleted)
    return {"exact_cleared": exact_deleted, "semantic_cleared": semantic_deleted}
