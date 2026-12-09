"""OpenAI-compatible ``/v1/embeddings`` client."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from ai_semantic_cache.vectors import to_normalized_float32


class OpenAIEmbedder:
    """Embed text through any OpenAI-compatible embeddings endpoint."""

    name = "openai"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        dimensions: int | None = None,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("an API key is required for the OpenAI embedding provider")
        if not base_url:
            raise ValueError("an embedding base URL is required")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimensions = dimensions or 0
        self._api_key = api_key
        self._requested_dimensions = dimensions
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout))

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/embeddings"

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        inputs = list(texts)
        if not inputs:
            return []
        payload: dict[str, Any] = {"model": self.model, "input": inputs}
        if self._requested_dimensions is not None:
            payload["dimensions"] = self._requested_dimensions

        response = await self._client.post(
            self.endpoint,
            json=payload,
            headers={"Authorization": f"Bearer {self._api_key}"},
        )
        response.raise_for_status()
        body = response.json()
        items = sorted(body.get("data", []), key=lambda item: item.get("index", 0))
        if len(items) != len(inputs):
            raise RuntimeError(
                f"embedding endpoint returned {len(items)} vectors for {len(inputs)} inputs"
            )
        vectors = [to_normalized_float32(item["embedding"]).tolist() for item in items]
        if vectors:
            self.dimensions = len(vectors[0])
        return vectors

    async def embed_one(self, text: str) -> list[float]:
        vectors = await self.embed([text])
        if not vectors:
            raise RuntimeError("embedding endpoint returned no vector")
        return vectors[0]

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
