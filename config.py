"""
Centralized, environment-driven configuration for the semantic LLM cache.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="APP_", extra="ignore")

    # --- Service ---
    service_name: str = "llm-semantic-cache"
    environment: str = "development"  # development | staging | production
    log_level: str = "INFO"
    log_json: bool = True

    # --- Redis (holds both the exact-match cache and the semantic vector index) ---
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: str | None = None
    redis_ssl: bool = False
    redis_max_connections: int = 50
    redis_socket_timeout_s: float = 5.0

    # --- Exact-match fast path ---
    exact_cache_key_prefix: str = "llmcache:exact"
    exact_cache_ttl_seconds: int = 3600

    # --- Semantic cache ---
    semantic_index_name: str = "llm-semantic-cache-index"
    semantic_key_prefix: str = "llmcache:sem"
    semantic_cache_ttl_seconds: int = 3600
    # Cosine distance threshold below which a cached entry counts as a hit.
    # Lower = stricter (fewer false-positive hits, more LLM calls).
    # This is empirical — tune it against your own prompt distribution
    # before trusting it in production. 0.05-0.15 is a reasonable start
    # for all-MiniLM-L6-v2 style embeddings.
    similarity_distance_threshold: float = 0.10
    # Max number of entries kept in the semantic cache. Enforced via a
    # Redis sorted set (score = last-access time) acting as an LRU index,
    # independent of Redis's own memory-based eviction.
    semantic_cache_max_entries: int = 5000
    # If true, a cache hit refreshes both recency (LRU) AND the TTL clock.
    # If false (default), a hit refreshes recency for LRU purposes but the
    # entry still expires on its original schedule. Sliding TTL trades
    # "keep genuinely hot answers around longer" against "stale answers
    # can live indefinitely if queried often" — choose deliberately.
    sliding_ttl: bool = False

    # --- Embedding model ---
    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_dims: int = 384

    # --- LLM backend ---
    llm_model: str = "claude-sonnet-5"
    llm_max_tokens: int = 1024
    llm_timeout_s: float = 30.0
    # Read by the Anthropic SDK from ANTHROPIC_API_KEY automatically;
    # exposed here only so config validation can fail fast at startup.
    anthropic_api_key: str | None = None

    # --- Request limits ---
    max_prompt_length: int = 4000

    # --- Rate limiting ---
    rate_limit_per_minute: int = 60

    # --- Auth for this service's own API ---
    api_key: str | None = None  # required in production; validated at startup


@lru_cache
def get_settings() -> Settings:
    return Settings()
