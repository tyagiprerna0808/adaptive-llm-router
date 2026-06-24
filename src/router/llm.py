"""Provider-agnostic chat adapter, used to actually call the model the router selected.

`LLM_PROVIDER` selects the backend: ``anthropic`` (default) | ``openai`` | ``ollama``.
Map each `ModelArm.name` to a concrete model id via `LLM_MODEL_<ARM>` env vars if you wish.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class AnthropicLLM:
    model: str

    def __post_init__(self) -> None:
        import anthropic

        self._client = anthropic.Anthropic()

    def complete(self, prompt: str, *, max_tokens: int = 1024) -> str:
        resp = self._client.messages.create(
            model=self.model, max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in resp.content if b.type == "text")


@dataclass
class OpenAILLM:
    model: str
    base_url: str | None = None
    api_key: str | None = None

    def __post_init__(self) -> None:
        import openai

        self._client = openai.OpenAI(base_url=self.base_url, api_key=self.api_key)

    def complete(self, prompt: str, *, max_tokens: int = 1024) -> str:
        resp = self._client.chat.completions.create(
            model=self.model, max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""


def make_llm(model: str):
    """Build a callable backend for a concrete model id under the current provider."""
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    if provider == "anthropic":
        return AnthropicLLM(model)
    if provider == "openai":
        return OpenAILLM(model)
    if provider == "ollama":
        return OpenAILLM(model, base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                         api_key="ollama")
    raise ValueError(f"unknown LLM_PROVIDER: {provider!r}")
