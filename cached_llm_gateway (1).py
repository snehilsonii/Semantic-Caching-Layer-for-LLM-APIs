"""
Same idea as before: ONE endpoint, shaped exactly like Anthropic's real
/v1/messages API. The difference now: instead of a placeholder cache,
this wires in your REAL two-tier cache (exact-match + semantic) from
the terminal script, unchanged.

  request comes in
      │
      ▼
  exact_cache_get(key)          <-- tier 1: byte-identical prompt?
      │
   hit │ miss
      │    ▼
      │  semantic_cache_lookup(prompt)   <-- tier 2: similar MEANING?
      │      │
      │   hit │ miss
      │      │    └──► call the REAL Anthropic API
      │      │              │
      │      │              ├──► exact_cache_put(key, response)
      │      │              └──► semantic_cache_store(prompt, response)
      ▼      ▼                          │
  X-Cache: HIT               X-Cache: MISS
"""

# ============================================================
# IMPORTS
# ============================================================

import time
import hashlib
import uuid
import asyncio

import numpy as np
from sentence_transformers import SentenceTransformer

from redis import Redis
from redisvl.index import SearchIndex
from redisvl.query import VectorQuery

import anthropic
from fastapi import FastAPI, Response
from pydantic import BaseModel


# ============================================================
# CONFIG — unchanged from your terminal script
# ============================================================

REDIS_HOST = "localhost"
REDIS_PORT = 6379

EXACT_CACHE_PREFIX = "exact"
EXACT_CACHE_TTL_SECONDS = 3600

SEMANTIC_INDEX_NAME = "semantic-cache-index"
SEMANTIC_KEY_PREFIX = "semantic"
EMBEDDING_DIMS = 384
SIMILARITY_DISTANCE_THRESHOLD = 0.10

LLM_MODEL = "claude-sonnet-5"
LLM_MAX_TOKENS = 1024


# ============================================================
# CONNECTIONS — set up once, when the module loads, not per-request
# ============================================================

redis_client = Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=False)
model = SentenceTransformer("all-MiniLM-L6-v2")
llm_client = anthropic.Anthropic()

semantic_schema = {
    "index": {"name": SEMANTIC_INDEX_NAME, "prefix": SEMANTIC_KEY_PREFIX},
    "fields": [
        {"name": "prompt", "type": "text"},
        {"name": "response", "type": "text"},
        {
            "name": "embedding",
            "type": "vector",
            "attrs": {
                "dims": EMBEDDING_DIMS,
                "datatype": "float32",
                "distance_metric": "cosine",
                "algorithm": "hnsw",
            },
        },
    ],
}

semantic_index = SearchIndex.from_dict(semantic_schema, redis_client=redis_client)

if not semantic_index.exists():
    semantic_index.create(overwrite=False)


# ============================================================
# YOUR CACHE FUNCTIONS — pasted in verbatim from the terminal script
# ============================================================

def generate_key(prompt: str) -> str:
    """Turns text into a fixed-length fingerprint, used as the tier-1 key."""
    hash_key = prompt.strip().lower()
    return hashlib.sha256(hash_key.encode()).hexdigest()


def exact_cache_get(key: str):
    """Tier 1 lookup: byte-identical prompt only."""
    raw_value = redis_client.get(f"{EXACT_CACHE_PREFIX}:{key}")
    if raw_value is None:
        return None
    return raw_value.decode()


def exact_cache_put(key: str, value: str) -> None:
    """Tier 1 store, with a TTL Redis enforces automatically."""
    redis_client.setex(f"{EXACT_CACHE_PREFIX}:{key}", EXACT_CACHE_TTL_SECONDS, value.encode())


def semantic_cache_lookup(prompt: str):
    """Tier 2 lookup: closest match BY MEANING, if close enough."""
    query_embedding = model.encode(prompt).astype(np.float32)

    query = VectorQuery(
        vector=query_embedding.tobytes(),
        vector_field_name="embedding",
        return_fields=["prompt", "response", "vector_distance"],
        num_results=1,
    )

    results = semantic_index.query(query)

    if not results:
        return None

    top_match = results[0]
    distance = float(top_match["vector_distance"])

    if distance > SIMILARITY_DISTANCE_THRESHOLD:
        return None

    return top_match["response"], distance


def semantic_cache_store(prompt: str, response: str) -> None:
    """Tier 2 store: adds this new answer so future similar wordings can find it."""
    embedding = model.encode(prompt).astype(np.float32)
    entry_id = f"{SEMANTIC_KEY_PREFIX}:{uuid.uuid4()}"
    semantic_index.load(
        [{"id": entry_id, "prompt": prompt, "response": response, "embedding": embedding.tobytes()}],
        id_field="id",
    )


# ============================================================
# REQUEST / RESPONSE SCHEMAS — mirror Anthropic's real /v1/messages shape
# ============================================================

class Message(BaseModel):
    role: str
    content: str


class MessagesRequest(BaseModel):
    model: str
    max_tokens: int
    messages: list[Message]


class ContentBlock(BaseModel):
    type: str = "text"
    text: str


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class MessagesResponse(BaseModel):
    id: str
    type: str = "message"
    role: str = "assistant"
    model: str
    content: list[ContentBlock]
    stop_reason: str = "end_turn"
    usage: Usage


# ============================================================
# THE APP
# ============================================================

app = FastAPI(title="Cached LLM Gateway")


@app.post("/v1/messages", response_model=MessagesResponse)
async def create_message(body: MessagesRequest, response: Response):
    # Only the latest user message is used as the cache key/query,
    # same simplification as the terminal script.
    prompt = body.messages[-1].content
    key = generate_key(prompt)

    # --- Tier 1: exact match ---
    cached_answer = exact_cache_get(key)

    if cached_answer is not None:
        response.headers["X-Cache"] = "HIT"
        response.headers["X-Cache-Tier"] = "exact"
        return MessagesResponse(
            id=f"msg_{uuid.uuid4().hex[:24]}",
            model=body.model,
            content=[ContentBlock(text=cached_answer)],
            usage=Usage(input_tokens=0, output_tokens=0),
        )

    # --- Tier 2: semantic match ---
    semantic_result = semantic_cache_lookup(prompt)

    if semantic_result is not None:
        cached_answer, distance = semantic_result

        # Backfill tier 1 so this exact wording is instant next time.
        exact_cache_put(key, cached_answer)

        response.headers["X-Cache"] = "HIT"
        response.headers["X-Cache-Tier"] = "semantic"
        response.headers["X-Cache-Distance"] = f"{distance:.4f}"
        return MessagesResponse(
            id=f"msg_{uuid.uuid4().hex[:24]}",
            model=body.model,
            content=[ContentBlock(text=cached_answer)],
            usage=Usage(input_tokens=0, output_tokens=0),
        )

    # --- Miss on both tiers: call the real LLM ---
    # asyncio.to_thread offloads this blocking network call to a
    # background thread so the event loop can keep serving other
    # requests while this one waits (see earlier explanation of
    # async/await for why this matters).
    real_response = await asyncio.to_thread(
        llm_client.messages.create,
        model=body.model,
        max_tokens=body.max_tokens,
        messages=[{"role": m.role, "content": m.content} for m in body.messages],
    )

    reply_text = "".join(block.text for block in real_response.content if block.type == "text")

    # Store in BOTH tiers so future identical or similar prompts are cached.
    exact_cache_put(key, reply_text)
    semantic_cache_store(prompt, reply_text)

    response.headers["X-Cache"] = "MISS"
    return MessagesResponse(
        id=real_response.id,
        model=real_response.model,
        content=[ContentBlock(text=reply_text)],
        stop_reason=real_response.stop_reason or "end_turn",
        usage=Usage(
            input_tokens=real_response.usage.input_tokens,
            output_tokens=real_response.usage.output_tokens,
        ),
    )
