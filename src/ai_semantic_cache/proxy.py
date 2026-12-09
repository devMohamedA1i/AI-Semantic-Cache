"""FastAPI OpenAI-compatible semantic cache proxy."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from ai_semantic_cache.config import Settings, get_settings
from ai_semantic_cache.embeddings.base import EmbeddingProvider
from ai_semantic_cache.embeddings.factory import build_embedder
from ai_semantic_cache.models import ChatCompletionRequest, ChatMessage, PurgeRequest
from ai_semantic_cache.store import CacheStore, LookupResult

logger = logging.getLogger("ai_semantic_cache")

CACHE_HEADER = "x-semantic-cache"
SIMILARITY_HEADER = "x-semantic-cache-similarity"
AGE_HEADER = "x-semantic-cache-age"
ENTRY_HEADER = "x-semantic-cache-entry"
HIT_COUNT_HEADER = "x-semantic-cache-hit-count"
NAMESPACE_HEADER = "x-semantic-cache-namespace"


class ProxyError(Exception):
    """An error rendered in the OpenAI error envelope."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        code: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code
        self.headers = headers or {}


def _error_response(
    status_code: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        {
            "error": {
                "message": message,
                "type": error_type,
                "param": None,
                "code": code,
            }
        },
        status_code=status_code,
        headers=headers,
    )


def _upstream_error(status_code: int, content: bytes) -> JSONResponse:
    """Translate an upstream failure into an OpenAI-style error response."""

    message = "Upstream request failed."
    code: str | None = None
    try:
        body = json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError):
        body = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or message)
            if error.get("code") is not None:
                code = str(error["code"])
        elif isinstance(error, str):
            message = error
    elif content:
        message = content.decode("utf-8", errors="replace").strip()[:500] or message

    mapped_status = 502 if status_code >= 500 else status_code
    return _error_response(
        mapped_status,
        message,
        error_type="upstream_error",
        code=code or "upstream_error",
    )


def _require_auth(request: Request) -> None:
    expected = request.app.state.settings.proxy_api_key
    if not expected:
        return
    header = request.headers.get("authorization", "")
    scheme, separator, token = header.partition(" ")
    if (
        not separator
        or scheme.lower() != "bearer"
        or not secrets.compare_digest(token.strip().encode(), expected.encode())
    ):
        raise ProxyError(
            401,
            "Invalid or missing bearer token.",
            error_type="authentication_error",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _content_text(content: str | list[dict[str, Any]] | None) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    return ""


def _extract_prompt(messages: list[ChatMessage]) -> str:
    parts: list[str] = []
    for message in messages:
        if message.role not in {"user", "assistant"}:
            continue
        text = _content_text(message.content).strip()
        if text:
            parts.append(f"{message.role}: {text}")
    if not parts:
        raise ProxyError(
            400,
            "messages must include non-empty user or assistant content",
            code="invalid_messages",
        )
    return "\n".join(parts)


def _fingerprint(model: str, prompt_text: str) -> str:
    digest = hashlib.sha256()
    digest.update(model.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(prompt_text.encode("utf-8"))
    return digest.hexdigest()


def _normalise_namespace(value: str | None, default: str) -> str:
    namespace = (value or default).strip()
    if not namespace:
        raise ProxyError(400, "namespace must not be empty", code="invalid_namespace")
    if len(namespace) > 255:
        raise ProxyError(400, "namespace is too long", code="invalid_namespace")
    return namespace


def _upstream_headers(settings: Settings) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if settings.upstream_api_key:
        headers["Authorization"] = f"Bearer {settings.upstream_api_key}"
    return headers


def _upstream_url(settings: Settings) -> str:
    return f"{settings.upstream_base_url.rstrip('/')}/chat/completions"


def _hit_response(result: LookupResult) -> JSONResponse:
    entry = result.entry
    return JSONResponse(
        entry.response,
        headers={
            CACHE_HEADER: "hit",
            SIMILARITY_HEADER: f"{result.similarity:.6f}",
            AGE_HEADER: f"{result.age_seconds:.3f}",
            ENTRY_HEADER: str(entry.id),
            HIT_COUNT_HEADER: str(entry.hit_count),
            NAMESPACE_HEADER: entry.namespace,
        },
    )


async def _safe_embed(embedder: EmbeddingProvider, text: str) -> list[float] | None:
    try:
        return await embedder.embed_one(text)
    except Exception:
        logger.exception("embedding failed; proxying without semantic cache")
        return None


async def _safe_lookup(
    store: CacheStore,
    *,
    namespace: str,
    model: str,
    embedding: list[float],
    threshold: float,
) -> LookupResult | None:
    try:
        return store.lookup(
            namespace=namespace,
            model=model,
            embedding=embedding,
            threshold=threshold,
        )
    except Exception:
        logger.exception("cache lookup failed; proxying without semantic cache")
        return None


async def _safe_store(
    store: CacheStore,
    *,
    namespace: str,
    model: str,
    prompt_text: str,
    fingerprint: str,
    embedding: list[float] | None,
    response: dict[str, Any],
    ttl_seconds: int,
) -> None:
    if embedding is None:
        return
    try:
        store.put(
            namespace=namespace,
            model=model,
            prompt_text=prompt_text,
            fingerprint=fingerprint,
            embedding=embedding,
            response=response,
            ttl_seconds=float(ttl_seconds) if ttl_seconds else None,
        )
    except Exception:
        logger.exception("failed to store response in semantic cache")


def _consume_sse_line(
    raw_line: bytes,
    aggregate: list[str],
    state: dict[str, Any],
) -> None:
    line = raw_line.decode("utf-8", errors="replace").strip()
    if not line.startswith("data:"):
        return
    data = line[5:].strip()
    if not data or data == "[DONE]":
        return
    try:
        event = json.loads(data)
    except json.JSONDecodeError:
        return
    if not isinstance(event, dict):
        return
    if isinstance(event.get("id"), str):
        state["id"] = event["id"]
    if isinstance(event.get("created"), int):
        state["created"] = event["created"]
    if isinstance(event.get("usage"), dict):
        state["usage"] = event["usage"]
    for choice in event.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if isinstance(delta, dict) and isinstance(delta.get("content"), str):
            aggregate.append(delta["content"])
        if choice.get("finish_reason"):
            state["finish_reason"] = str(choice["finish_reason"])


async def _relay_stream(
    upstream: httpx.Response,
    *,
    store: CacheStore,
    embedder: EmbeddingProvider,
    namespace: str,
    model: str,
    prompt_text: str,
    fingerprint: str,
    ttl_seconds: int,
) -> AsyncIterator[bytes]:
    aggregate: list[str] = []
    state: dict[str, Any] = {"id": None, "created": None, "usage": None, "finish_reason": None}
    buffer = b""
    try:
        async for chunk in upstream.aiter_raw():
            yield chunk
            buffer += chunk
            while b"\n" in buffer:
                raw_line, buffer = buffer.split(b"\n", 1)
                _consume_sse_line(raw_line, aggregate, state)
        if buffer:
            _consume_sse_line(buffer, aggregate, state)
    finally:
        await upstream.aclose()

    if not aggregate:
        return

    response: dict[str, Any] = {
        "id": state["id"] or f"chatcmpl-cache-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": state["created"] or int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "".join(aggregate)},
                "finish_reason": state["finish_reason"] or "stop",
            }
        ],
    }
    if state["usage"] is not None:
        response["usage"] = state["usage"]

    embedding = await _safe_embed(embedder, prompt_text)
    await _safe_store(
        store,
        namespace=namespace,
        model=model,
        prompt_text=prompt_text,
        fingerprint=fingerprint,
        embedding=embedding,
        response=response,
        ttl_seconds=ttl_seconds,
    )


def create_app(
    settings: Settings | None = None,
    *,
    store: CacheStore | None = None,
    embedder: EmbeddingProvider | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Build the proxy application.

    ``transport`` and ``http_client`` exist for tests and custom deployments;
    injected resources are not closed by the application lifespan.
    """

    if transport is not None and http_client is not None:
        raise ValueError("provide either transport or http_client, not both")

    config = settings or get_settings()
    owns_store = store is None
    cache = store or CacheStore(
        config.cache_db_path,
        max_entries_per_namespace=config.max_entries_per_namespace,
    )
    owns_http = http_client is None
    owns_embedder = embedder is None
    if http_client is None:
        timeout = httpx.Timeout(
            config.upstream_timeout_seconds,
            connect=min(10.0, config.upstream_timeout_seconds),
        )
        http_client = httpx.AsyncClient(transport=transport, timeout=timeout)
    if embedder is None:
        embedder = build_embedder(config)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_embedder and hasattr(embedder, "aclose"):
                await embedder.aclose()  # type: ignore[attr-defined]
            if owns_http:
                await http_client.aclose()
            if owns_store:
                cache.close()

    app = FastAPI(
        title="ai-semantic-cache",
        version="0.1.0",
        description="OpenAI-compatible proxy that serves semantically similar cached completions.",
        lifespan=lifespan,
    )
    app.state.settings = config
    app.state.cache = cache
    app.state.embedder = embedder
    app.state.http = http_client

    @app.exception_handler(ProxyError)
    async def proxy_error_handler(_: Request, exc: ProxyError) -> JSONResponse:
        return _error_response(
            exc.status_code,
            exc.message,
            error_type=exc.error_type,
            code=exc.code,
            headers=exc.headers,
        )

    @app.get("/")
    async def root() -> dict[str, Any]:
        return {
            "name": "ai-semantic-cache",
            "version": "0.1.0",
            "provider": embedder.name,
            "similarity_threshold": config.similarity_threshold,
            "schema_version": cache.schema_version,
        }

    @app.get("/health")
    @app.get("/health/live")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    async def ready() -> JSONResponse:
        try:
            if not cache.ping():
                raise RuntimeError("database ping failed")
        except Exception:
            logger.exception("readiness check failed")
            return JSONResponse(
                {"status": "unavailable", "error": "cache database unreachable"},
                status_code=503,
            )
        return JSONResponse(
            {
                "status": "ready",
                "schema_version": cache.schema_version,
                "embedding_provider": embedder.name,
            }
        )

    @app.post("/v1/chat/completions", dependencies=[Depends(_require_auth)])
    async def chat_completions(request: Request) -> Response:
        try:
            payload = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ProxyError(400, "Request body must be valid JSON.", code="invalid_json") from exc
        if not isinstance(payload, dict):
            raise ProxyError(400, "Request body must be a JSON object.", code="invalid_json")

        try:
            parsed = ChatCompletionRequest.model_validate(payload)
        except ValidationError as exc:
            first = exc.errors()[0]
            location = ".".join(str(part) for part in first["loc"])
            message = f"{location}: {first['msg']}" if location else str(first["msg"])
            raise ProxyError(400, message, code="invalid_request") from exc

        namespace = _normalise_namespace(
            request.headers.get(NAMESPACE_HEADER) or request.headers.get("x-namespace"),
            config.default_namespace,
        )
        prompt_text = _extract_prompt(parsed.messages)
        fingerprint = _fingerprint(parsed.model, prompt_text)
        url = _upstream_url(config)
        headers = _upstream_headers(config)

        if parsed.stream:
            headers["Accept"] = "text/event-stream"
            try:
                upstream_request = http_client.build_request(
                    "POST", url, json=payload, headers=headers
                )
                upstream = await http_client.send(upstream_request, stream=True)
            except httpx.HTTPError as exc:
                return _error_response(
                    502,
                    f"Upstream request failed: {exc.__class__.__name__}.",
                    error_type="upstream_error",
                    code="upstream_unavailable",
                )
            if upstream.status_code >= 400:
                content = await upstream.aread()
                await upstream.aclose()
                return _upstream_error(upstream.status_code, content)
            return StreamingResponse(
                _relay_stream(
                    upstream,
                    store=cache,
                    embedder=embedder,
                    namespace=namespace,
                    model=parsed.model,
                    prompt_text=prompt_text,
                    fingerprint=fingerprint,
                    ttl_seconds=config.ttl_seconds,
                ),
                media_type="text/event-stream",
                headers={
                    CACHE_HEADER: "miss",
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        embedding = await _safe_embed(embedder, prompt_text)
        hit = None
        if embedding is not None:
            hit = await _safe_lookup(
                cache,
                namespace=namespace,
                model=parsed.model,
                embedding=embedding,
                threshold=config.similarity_threshold,
            )
        if hit is not None:
            return _hit_response(hit)

        try:
            upstream = await http_client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            return _error_response(
                502,
                f"Upstream request failed: {exc.__class__.__name__}.",
                error_type="upstream_error",
                code="upstream_unavailable",
            )
        if upstream.status_code >= 400:
            return _upstream_error(upstream.status_code, upstream.content)
        try:
            response_payload = upstream.json()
        except ValueError:
            return _error_response(
                502,
                "Upstream returned a non-JSON response.",
                error_type="upstream_error",
                code="invalid_upstream_response",
            )
        if not isinstance(response_payload, dict):
            return _error_response(
                502,
                "Upstream returned an unexpected response body.",
                error_type="upstream_error",
                code="invalid_upstream_response",
            )

        await _safe_store(
            cache,
            namespace=namespace,
            model=parsed.model,
            prompt_text=prompt_text,
            fingerprint=fingerprint,
            embedding=embedding,
            response=response_payload,
            ttl_seconds=config.ttl_seconds,
        )
        return JSONResponse(
            response_payload,
            status_code=upstream.status_code,
            headers={CACHE_HEADER: "miss"},
        )

    @app.get("/admin/stats", dependencies=[Depends(_require_auth)])
    async def admin_stats() -> dict[str, Any]:
        stats = cache.stats()
        stats["embedding"] = {
            "provider": embedder.name,
            "dimensions": embedder.dimensions,
        }
        stats["similarity_threshold"] = config.similarity_threshold
        stats["ttl_seconds"] = config.ttl_seconds
        return stats

    @app.post("/admin/purge", dependencies=[Depends(_require_auth)])
    async def admin_purge(payload: PurgeRequest | None = None) -> dict[str, int]:
        request_payload = payload or PurgeRequest()
        deleted = cache.purge(
            namespace=request_payload.namespace,
            model=request_payload.model,
            expired_only=request_payload.expired_only,
        )
        return {"deleted": deleted}

    return app
