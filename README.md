# LLM Semantic Cache

A FastAPI microservice that sits in front of an LLM and avoids
re-running inference for prompts that mean the same thing as one
already answered recently — not just prompts that are byte-identical.

## Why two cache tiers

```
prompt ──► [1] exact-match cache (Redis, hash lookup)
              │ hit  → return instantly, zero embedding, zero LLM cost
              │ miss
              ▼
           [2] semantic cache (Redis + RedisVL vector index)
              │ hit  → return cached answer, zero LLM cost
              │        (cost paid: one embedding call)
              │ miss
              ▼
           [3] call the LLM (the expensive path)
              │
              ▼
           store result in BOTH tiers for next time
```

- **Tier 1 (exact match)** is a plain Redis `GET`/`SETEX` on a hash of
  the normalized prompt. It exists purely to skip the embedding step
  entirely for literal repeats (retries, polling, identical UI
  actions) — those are common and shouldn't cost an embedding call.
- **Tier 2 (semantic match)** is where the real savings come from. It
  embeds the prompt and does a cosine-similarity vector search over
  previously-answered prompts. If the nearest neighbor is within
  `APP_SIMILARITY_DISTANCE_THRESHOLD`, its cached response is reused
  even though the wording differs.

This is the key difference from the original single-tier, exact-hash
cache: `"What's the capital of France?"` and `"capital city of
france?"` hash to completely different keys and would both trigger an
LLM call under exact-hash caching. Under this design, the second one
hits tier 2 and never touches the LLM.

## Tuning the similarity threshold

`APP_SIMILARITY_DISTANCE_THRESHOLD` (cosine distance, lower = stricter)
is the single most important knob in this service, and it is
empirical — it depends on your embedding model and the kind of prompts
you actually see. Too loose, and unrelated prompts get served the
wrong cached answer. Too strict, and you get few semantic hits and
barely improve on exact-match. Start around 0.10, log every
`semantic_near_miss` at first with a slightly relaxed threshold, and
tighten or loosen based on how many of those are actually the "same
question" to a human reviewer.

## Eviction: LRU + TTL, and why both

- **TTL** (`APP_SEMANTIC_CACHE_TTL_SECONDS`) bounds how long an answer
  can be replayed before it's considered stale — important if the
  underlying facts change or the LLM/model version changes.
- **LRU by entry count** (`APP_SEMANTIC_CACHE_MAX_ENTRIES`) bounds how
  much the cache grows regardless of TTL, implemented with a Redis
  sorted set (`ZADD`/`ZPOPMIN`) tracking last-access time per entry,
  independent of Redis's own `maxmemory-policy`. This gives you an
  explicit, predictable cap on cache size rather than relying on
  Redis's memory-pressure eviction, which can behave unpredictably
  under mixed workloads if this cache shares a Redis instance with
  other data.
- **`APP_SLIDING_TTL`** (default `false`) controls whether a cache hit
  also resets the TTL clock. Off means: an answer is only ever
  replayed for a fixed TTL window from when it was first generated,
  however often it's hit — good if you want cached answers to
  periodically refresh from the live LLM. On means: hot answers can
  live indefinitely as long as they keep getting hit — good for
  maximizing cost savings on stable, frequently-asked prompts, but
  means a wrong or outdated answer that's popular could persist a long
  time. Pick deliberately; don't leave this on the default without
  thinking about which trade-off matches your use case.

## Running locally

```bash
cp .env.example .env
# fill in ANTHROPIC_API_KEY in .env
docker run -p 6379:6379 redis/redis-stack-server:latest   # RedisVL needs the search module
pip install -r requirements.txt
uvicorn app.main:app --reload
```

```bash
curl -X POST localhost:8000/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is the capital of France?"}'
# cache_tier: "miss" — first time, hits the real LLM

curl -X POST localhost:8000/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "capital city of france?"}'
# cache_tier: "semantic" — different wording, same meaning, no LLM call
```

## Endpoints

| Method | Path              | Auth | Purpose                                    |
|--------|-------------------|------|---------------------------------------------|
| GET    | `/healthz`        | none | LB health/readiness probe                    |
| POST   | `/v1/generate`    | API key | Cached-or-live LLM completion             |
| POST   | `/v1/cache/clear` | API key | Flush both cache tiers                    |

## Behind a load balancer

- All state (both cache tiers, the LRU index) lives in Redis, so every
  replica is stateless and interchangeable — point the LB at `/healthz`,
  which checks Redis connectivity, embedding-model load state, and
  vector-index readiness.
- The embedding model loads once per replica at startup (see
  `app/embeddings.py`), not per request.
- Rate limiting (`slowapi`) is currently per-replica in-memory, so the
  effective global limit is `APP_RATE_LIMIT_PER_MINUTE × replica count`
  unless you point it at a Redis-backed limiter storage URI instead.
- `index.create(overwrite=False)` — deliberately idempotent, so a
  rolling deploy where every replica calls `ensure_ready()` on boot
  never wipes cached answers other replicas already populated.

## What's intentionally out of scope here

- A real embedding-quality eval harness to validate the similarity
  threshold — described above, but not automated here.
- CI/CD, tracing, and a document/knowledge-ingestion pipeline (this
  service caches *LLM answers*, it doesn't do retrieval over a
  document corpus).
