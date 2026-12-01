"""
Tier 1 of the cache: exact-string match on the normalized prompt.

Why keep this alongside the semantic cache: an embedding + vector
search round trip is real work (model inference + a Redis query).
If a client sends the literal same prompt twice in a row (very common
for retries, polling, or repeated UI actions), we shouldn't pay for
an embedding pass just to discover what a dict lookup would have told
us instantly. This tier is checked first; the semantic tier (tier 2)
only runs on a miss here.
"""
from __future__ import annotations

import json
import logging

from redis import Redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

_SENTINEL_MISS = object()


class ExactMatchCache:
    def __init__(self, redis_client: Redis, key_prefix: str, ttl_seconds: int):
        self._redis = redis_client
        self._prefix = key_prefix
        self._ttl = ttl_seconds

    def _namespaced(self, key: str) -> str:
        return f"{self._prefix}:{key}"

    def get(self, key: str) -> str | object:
        try:
            raw = self._redis.get(self._namespaced(key))
        except RedisError:
            logger.warning("exact_cache_get_failed", exc_info=True)
            return _SENTINEL_MISS

        if raw is None:
            return _SENTINEL_MISS

        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return _SENTINEL_MISS

    def put(self, key: str, value: str) -> None:
        try:
            self._redis.setex(self._namespaced(key), self._ttl, json.dumps(value))
        except RedisError:
            logger.warning("exact_cache_put_failed", exc_info=True)

    def clear_all(self) -> int:
        deleted = 0
        try:
            for k in self._redis.scan_iter(match=f"{self._prefix}:*", count=500):
                self._redis.delete(k)
                deleted += 1
        except RedisError:
            logger.warning("exact_cache_clear_failed", exc_info=True)
        return deleted

    @staticmethod
    def is_miss(value: object) -> bool:
        return value is _SENTINEL_MISS
