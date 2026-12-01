"""
Pydantic models for request validation and response shaping.
"""
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.config import get_settings


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)

    @field_validator("prompt")
    @classmethod
    def sanitize_and_bound(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("prompt must not be blank")
        max_len = get_settings().max_prompt_length
        if len(v) > max_len:
            raise ValueError(f"prompt exceeds max length of {max_len} characters")
        return v


class GenerateResponse(BaseModel):
    response: str
    cache_tier: Literal["exact", "semantic", "miss"]
    similarity_distance: float | None = None  # populated only on a semantic hit
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    redis_connected: bool
    model_loaded: bool
    index_ready: bool


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    request_id: str | None = None
