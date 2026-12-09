"""Request models for the proxy and admin API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """A single OpenAI chat message; unknown fields are preserved."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    """The parts of a chat completion request the proxy needs to understand."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False


class PurgeRequest(BaseModel):
    """Filters for the admin purge endpoint."""

    namespace: str | None = None
    model: str | None = None
    expired_only: bool = False
