"""
Tier 2 of the cache: semantic (embedding) similarity match.

This is the actual point of the service: two prompts that are worded
differently but mean the same thing ("What's the capital of France?"
vs "capital city of france?") should hit the SAME cache entry, so the
LLM is only ever asked once for a given *meaning*, not once per exact
string. An exact-hash cache (as in the original script) cannot do
this — it will call the LLM again for every rephrasing.

Storage model (Redis hashes, indexed by RedisVL for vector search):
  key:   {prefix}:{uuid}
  hash fields:
    prompt     (text)   -- original prompt, for debugging/audit
    response   (text)   -- the cached LLM response we replay on a hit
    embedding  (vector)  -- float32 bytes, used for similarity search

LRU (by entry count, not memory pressure) is implemented explicitly
with a Redis sorted set as a recency index, because we want a hard cap
on *number of cached answers* regardless of how much memory Redis has
available — independent of whatever `maxmemory-policy` the Redis
instance is configured with.

TTL (by time) is implemented with a plain Redis EXPIRE on each hash
key. When a hash key expires, RediSearch automatically drops it from
the vector index too (it listens for key expiry), so no separate
cleanup job is needed for the index itself — only for the LRU sorted
set, which we prune lazily on each write.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass

from redis import Redis
from redis.exceptions import RedisError
from redisvl.index import SearchIndex
from redisvl.query import VectorQuery

from app.embeddings import EmbeddingModel

logger = logging.getLogger(__name__)


@dataclass
class SemanticHit:
    response: str
    distance: float
    matched_key: str


class SemanticCache:
    def __init__(
        self,
        redis_client: Redis,
        embedding_model: EmbeddingModel,
        index_name: str,
        key_prefix: str,
        embedding_dims: int,
        ttl_seconds: int,
        distance_threshold: float,
        max_entries: int,
        sliding_ttl: bool,
    ):
        self._redis = redis_client
        self._model = embedding_model
        self._index_name = index_name
        self._prefix = key_prefix
        self._dims = embedding_dims
        self._ttl = ttl_seconds
        self._threshold = distance_threshold
        self._max_entries = max_entries
        self._sliding_ttl = sliding_ttl
        self._lru_zset_key = f"{key_prefix}:lru_index"
        self._index: SearchIndex | None = None

    def _schema(self) -> dict:
        return {
            "index": {"name": self._index_name, "prefix": self._prefix},
            "fields": [
                {"name": "prompt", "type": "text"},
                # Stored for retrieval on a hit; not used for filtering,
                # so we skip full-text indexing overhead on it.
                {"name": "response", "type": "text", "attrs": {"no_index": True}},
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": self._dims,
                        "datatype": "float32",
                        "distance_metric": "cosine",
                        "algorithm": "hnsw",
                    },
                },
            ],
        }

    def ensure_ready(self) -> None:
        self._index = SearchIndex.from_dict(self._schema(), redis_client=self._redis)
        if self._index.exists():
            logger.info("semantic_index_already_exists", extra={"index": self._index_name})
            return
        logger.info("creating_semantic_index", extra={"index": self._index_name})
        self._index.create(overwrite=False)

    @property
    def is_ready(self) -> bool:
        return self._index is not None and self._index.exists()

    def lookup(self, prompt: str) -> SemanticHit | None:
        """Embeds the prompt and searches for the nearest cached
        entry. Returns None if nothing is within the distance
        threshold (i.e. nothing similar enough to safely reuse)."""
        if self._index is None:
            raise RuntimeError("SemanticCache.ensure_ready() must be called first")

        query_embedding = self._model.encode(prompt)

        q = VectorQuery(
            vector=query_embedding.tobytes(),
            vector_field_name="embedding",
            return_fields=["prompt", "response", "vector_distance"],
            num_results=1,
        )

        try:
            results = self._index.query(q)
        except RedisError:
            logger.warning("semantic_lookup_failed", exc_info=True)
            return None

        if not results:
            return None

        top = results[0]
        distance = float(top["vector_distance"])

        if distance > self._threshold:
            logger.info(
                "semantic_near_miss",
                distance=distance,
                threshold=self._threshold,
            )
            return None

        matched_key = top["id"]
        self._touch(matched_key)
        return SemanticHit(response=top["response"], distance=distance, matched_key=matched_key)

    def store(self, prompt: str, response: str) -> None:
        """Adds a new cache entry and evicts the least-recently-used
        entry if this insert pushes us over max_entries."""
        if self._index is None:
            raise RuntimeError("SemanticCache.ensure_ready() must be called first")

        embedding = self._model.encode(prompt)
        entry_id = f"{self._prefix}:{uuid.uuid4()}"

        try:
            self._index.load(
                [{"id": entry_id, "prompt": prompt, "response": response, "embedding": embedding.tobytes()}],
                id_field="id",
            )
            self._redis.expire(entry_id, self._ttl)
            self._redis.zadd(self._lru_zset_key, {entry_id: time.time()})
        except RedisError:
            logger.warning("semantic_store_failed", exc_info=True)
            return

        self._evict_if_over_capacity()

    def _touch(self, key: str) -> None:
        """Called on a cache hit: marks the entry as recently used for
        LRU purposes, and optionally slides its TTL forward."""
        try:
            self._redis.zadd(self._lru_zset_key, {key: time.time()})
            if self._sliding_ttl:
                self._redis.expire(key, self._ttl)
        except RedisError:
            logger.warning("semantic_touch_failed", exc_info=True)

    def _evict_if_over_capacity(self) -> None:
        try:
            count = self._redis.zcard(self._lru_zset_key)
            excess = count - self._max_entries
            if excess <= 0:
                return

            oldest = self._redis.zpopmin(self._lru_zset_key, excess)
            for member, _score in oldest:
                key = member.decode() if isinstance(member, bytes) else member
                self._redis.delete(key)  # removes it from the vector index too
            logger.info("semantic_cache_evicted", count=len(oldest))
        except RedisError:
            logger.warning("semantic_eviction_failed", exc_info=True)

    def clear_all(self) -> int:
        deleted = 0
        try:
            for k in self._redis.scan_iter(match=f"{self._prefix}:*", count=500):
                self._redis.delete(k)
                deleted += 1
            self._redis.delete(self._lru_zset_key)
        except RedisError:
            logger.warning("semantic_clear_failed", exc_info=True)
        return deleted
