"""Streaming proxy tests: SSE relay, aggregation, and post-stream caching."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx

from ai_semantic_cache.config import Settings

CHAT_PATH = "/v1/chat/completions"


def _stream_body(prompt: str) -> dict:
    return {
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": prompt}],
    }


def _non_stream_body(prompt: str) -> dict:
    return {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": prompt}],
    }


def _sse(events: list[dict | str]) -> bytes:
    lines = []
    for event in events:
        if isinstance(event, str):
            lines.append(f"data: {event}\n\n")
        else:
            lines.append(f"data: {json.dumps(event)}\n\n")
    return "".join(lines).encode()


class _ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


def _streaming_response(payload: bytes) -> httpx.Response:
    split = max(1, len(payload) // 3)
    chunks = [payload[index : index + split] for index in range(0, len(payload), split)]
    return httpx.Response(
        200,
        stream=_ChunkStream(chunks),
        headers={"content-type": "text/event-stream"},
    )


def test_stream_is_relayed_and_cached_after_completion(
    settings: Settings,
    client_factory: Callable,
) -> None:
    calls: list[dict] = []
    stream_payload = _sse(
        [
            {
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "Hello"},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": None}],
            },
            {
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
            "[DONE]",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if body.get("stream"):
            return _streaming_response(stream_payload)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-nonstream",
                "object": "chat.completion",
                "created": 1_700_000_001,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "should not be used"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    with client_factory(settings, handler) as client:
        streamed = client.post(CHAT_PATH, json=_stream_body("Tell me a greeting"))
        assert streamed.status_code == 200
        assert streamed.headers["content-type"].startswith("text/event-stream")
        assert streamed.headers["x-semantic-cache"] == "miss"
        assert streamed.text.index("Hello") < streamed.text.index("world")
        assert "[DONE]" in streamed.text

        cached = client.post(CHAT_PATH, json=_non_stream_body("Tell me a greeting"))
        assert cached.status_code == 200
        assert cached.headers["x-semantic-cache"] == "hit"
        assert cached.json()["choices"][0]["message"]["content"] == "Hello world"
        assert cached.json()["usage"]["total_tokens"] == 7
        assert cached.json()["id"] == "chatcmpl-stream"

        stats = client.get("/admin/stats").json()
        assert stats["totals"]["entries"] == 1

    assert len(calls) == 1


def test_stream_without_usage_is_stored_without_usage(
    settings: Settings,
    client_factory: Callable,
) -> None:
    stream_payload = _sse(
        [
            {
                "id": "chatcmpl-nousage",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": "gpt-4o-mini",
                "choices": [
                    {"index": 0, "delta": {"content": "No usage here"}, "finish_reason": None}
                ],
            },
            {
                "id": "chatcmpl-nousage",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
            "[DONE]",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("stream"):
            return _streaming_response(stream_payload)
        return httpx.Response(200, json={"unexpected": True})

    with client_factory(settings, handler) as client:
        client.post(CHAT_PATH, json=_stream_body("No usage please"))
        cached = client.post(CHAT_PATH, json=_non_stream_body("No usage please"))

    assert cached.headers["x-semantic-cache"] == "hit"
    assert cached.json()["choices"][0]["message"]["content"] == "No usage here"
    assert "usage" not in cached.json()


def test_stream_requests_do_not_read_the_cache(
    settings: Settings,
    client_factory: Callable,
) -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if body.get("stream"):
            return _streaming_response(
                _sse(
                    [
                        {
                            "id": "s",
                            "object": "chat.completion.chunk",
                            "created": 1,
                            "model": "gpt-4o-mini",
                            "choices": [
                                {"index": 0, "delta": {"content": "fresh"}, "finish_reason": "stop"}
                            ],
                        },
                        "[DONE]",
                    ]
                )
            )
        return httpx.Response(
            200,
            json={
                "id": "cached",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "old"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    with client_factory(settings, handler) as client:
        client.post(CHAT_PATH, json=_non_stream_body("Repeated question"))
        streamed = client.post(CHAT_PATH, json=_stream_body("Repeated question"))

    assert streamed.headers["x-semantic-cache"] == "miss"
    assert "fresh" in streamed.text
    assert len(calls) == 2


def test_stream_upstream_error_is_openai_shaped(
    settings: Settings,
    client_factory: Callable,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": {"message": "rate limited", "code": "rate_limit_exceeded"}},
        )

    with client_factory(settings, handler) as client:
        response = client.post(CHAT_PATH, json=_stream_body("Hello"))

    assert response.status_code == 429
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"] == {
        "message": "rate limited",
        "type": "upstream_error",
        "param": None,
        "code": "rate_limit_exceeded",
    }
