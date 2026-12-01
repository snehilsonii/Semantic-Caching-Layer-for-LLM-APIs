"""
Thin wrapper around the actual LLM call. This is the expensive,
slow, rate-limited operation the whole cache exists to avoid repeating
for semantically-equivalent prompts.

Swap the body of `generate()` for whatever LLM backend you actually
use (Anthropic, OpenAI, a self-hosted model server, etc.) — the rest
of the service only depends on this class's interface, not on any
particular provider.
"""
from __future__ import annotations

import logging

import anthropic

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, model: str, max_tokens: int, timeout_s: float, api_key: str | None = None):
        # If api_key is None, the SDK falls back to the ANTHROPIC_API_KEY
        # env var automatically.
        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout_s)
        self._model = model
        self._max_tokens = max_tokens

    def generate(self, prompt: str) -> str:
        """Blocking call to the LLM. Raises on failure — callers
        decide how to translate that into an HTTP response; we don't
        swallow errors here because a silent fallback could mask a
        real outage."""
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")
