"""End-to-end proxy tests using httpx.MockTransport."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from ai_semantic_cache.config import Settings
from ai_semantic_cache.store import CacheStore

CHAT_PATH = "/v1/chat/completions"


def _request_body(prompt: str, model: str = "gpt-4o-mini", **extra: object) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        **extra,
    }


def test_cache_miss_then_semantic_hit(
    settings: Settings,
    client_factory: Callable,
    completion_payload: Callable,
) -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=completion_payload("Paris is the capital."))

    with client_factory(settings, handler) as client:
        first = client.post(CHAT_PATH, json=_request_body("What is the capital of France?"))
        assert first.status_code == 200
        assert first.headers["x-semantic-cache"] == "miss"
        assert first.json()["choices"][0]["message"]["content"] == "Paris is the capital."

        second = client.post(CHAT_PATH, json=_request_body("what is the capital of france"))
        assert second.status_code == 200
        assert second.headers["x-semantic-cache"] == "hit"
        assert second.json()["choices"][0]["message"]["content"] == "Paris is the capital."
        assert float(second.headers["x-semantic-cache-similarity"]) == pytest.approx(1.0)
        assert float(second.headers["x-semantic-cache-age"]) >= 0.0
        assert second.headers["x-semantic-cache-hit-count"] == "1"
        assert second.headers["x-semantic-cache-entry"]
        assert second.headers["x-semantic-cache-namespace"] == "default"

        stats = client.get("/admin/stats").json()
        assert stats["totals"]["entries"] == 1
        assert stats["totals"]["hits"] == 1

    assert len(calls) == 1


def test_hit_age_uses_store_clock(
    settings: Settings,
    client_factory: Callable,
    completion_payload: Callable,
    tmp_path,
) -> None:
    now = [1_000.0]
    cache = CacheStore(tmp_path / "clock.db", clock=lambda: now[0])
    try:

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=completion_payload())

        with client_factory(settings, handler, cache=cache) as client:
            client.post(CHAT_PATH, json=_request_body("Explain WAL mode"))
            now[0] += 7.5
            hit = client.post(CHAT_PATH, json=_request_body("Explain WAL mode"))
            assert hit.headers["x-semantic-cache"] == "hit"
            assert float(hit.headers["x-semantic-cache-age"]) == pytest.approx(7.5)
    finally:
        cache.close()


def test_models_are_isolated(
    settings: Settings,
    client_factory: Callable,
    completion_payload: Callable,
) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=completion_payload())

    with client_factory(settings, handler) as client:
        first = client.post(CHAT_PATH, json=_request_body("Summarise this ticket", model="model-a"))
        second = client.post(
            CHAT_PATH, json=_request_body("Summarise this ticket", model="model-b")
        )

    assert first.headers["x-semantic-cache"] == "miss"
    assert second.headers["x-semantic-cache"] == "miss"
    assert len(calls) == 2


def test_namespaces_are_isolated(
    settings: Settings,
    client_factory: Callable,
    completion_payload: Callable,
) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=completion_payload())

    with client_factory(settings, handler) as client:
        first = client.post(
            CHAT_PATH,
            json=_request_body("Draft a release note"),
            headers={"x-semantic-cache-namespace": "alpha"},
        )
        second = client.post(
            CHAT_PATH,
            json=_request_body("Draft a release note"),
            headers={"x-semantic-cache-namespace": "beta"},
        )
        stats = client.get("/admin/stats").json()

    assert first.headers["x-semantic-cache"] == "miss"
    assert second.headers["x-semantic-cache"] == "miss"
    assert len(calls) == 2
    assert {item["name"] for item in stats["namespaces"]} == {"alpha", "beta"}


def test_distant_prompt_below_threshold_is_a_miss(
    settings: Settings,
    client_factory: Callable,
    completion_payload: Callable,
) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=completion_payload())

    with client_factory(settings, handler) as client:
        client.post(CHAT_PATH, json=_request_body("What is the capital of France?"))
        second = client.post(
            CHAT_PATH,
            json=_request_body("Write a Python function to reverse a linked list"),
        )
        stats = client.get("/admin/stats").json()

    assert second.headers["x-semantic-cache"] == "miss"
    assert len(calls) == 2
    assert stats["totals"]["entries"] == 2


def test_multimodal_text_parts_are_supported(
    settings: Settings,
    client_factory: Callable,
    completion_payload: Callable,
) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=completion_payload())

    body = {
        "model": "gpt-4o-mini",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this architecture"},
                    {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}},
                ],
            }
        ],
    }
    with client_factory(settings, handler) as client:
        first = client.post(CHAT_PATH, json=body)
        second = client.post(CHAT_PATH, json=body)

    assert first.status_code == 200
    assert second.headers["x-semantic-cache"] == "hit"
    assert len(calls) == 1


def test_upstream_500_becomes_openai_error(
    settings: Settings,
    client_factory: Callable,
) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            500,
            json={"error": {"message": "upstream exploded", "code": "server_error"}},
        )

    with client_factory(settings, handler) as client:
        response = client.post(CHAT_PATH, json=_request_body("Hello"))
        stats = client.get("/admin/stats").json()

    assert response.status_code == 502
    assert response.json()["error"] == {
        "message": "upstream exploded",
        "type": "upstream_error",
        "param": None,
        "code": "server_error",
    }
    assert len(calls) == 1
    assert stats["totals"]["entries"] == 0


def test_upstream_transport_failure_becomes_openai_error(
    settings: Settings,
    client_factory: Callable,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with client_factory(settings, handler) as client:
        response = client.post(CHAT_PATH, json=_request_body("Hello"))

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_error"
    assert response.json()["error"]["code"] == "upstream_unavailable"


def test_invalid_json_returns_openai_error(settings: Settings, client_factory: Callable) -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        return httpx.Response(200, json={})

    with client_factory(settings, handler) as client:
        response = client.post(
            CHAT_PATH, content=b"{not json", headers={"content-type": "application/json"}
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_json"


def test_missing_user_content_is_rejected(
    settings: Settings,
    client_factory: Callable,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        return httpx.Response(200, json={})

    with client_factory(settings, handler) as client:
        response = client.post(
            CHAT_PATH,
            json={"model": "m", "messages": [{"role": "system", "content": "be nice"}]},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_messages"


def test_bearer_auth_protects_v1_and_admin_but_not_health(
    settings: Settings,
    client_factory: Callable,
    completion_payload: Callable,
) -> None:
    secured = settings.model_copy(update={"proxy_api_key": "sekret"})
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=completion_payload())

    with client_factory(secured, handler) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health/ready").status_code == 200

        missing = client.post(CHAT_PATH, json=_request_body("Hello"))
        assert missing.status_code == 401
        assert missing.headers["www-authenticate"] == "Bearer"
        assert missing.json()["error"]["type"] == "authentication_error"

        wrong = client.post(
            CHAT_PATH,
            json=_request_body("Hello"),
            headers={"Authorization": "Bearer wrong"},
        )
        assert wrong.status_code == 401

        allowed = client.post(
            CHAT_PATH,
            json=_request_body("Hello"),
            headers={"Authorization": "Bearer sekret"},
        )
        assert allowed.status_code == 200
        assert allowed.headers["x-semantic-cache"] == "miss"

        assert client.get("/admin/stats").status_code == 401
        assert (
            client.get("/admin/stats", headers={"Authorization": "Bearer sekret"}).status_code
            == 200
        )

    assert len(calls) == 1


def test_stats_and_purge_endpoints(
    settings: Settings,
    client_factory: Callable,
    completion_payload: Callable,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=completion_payload())

    with client_factory(settings, handler) as client:
        client.post(
            CHAT_PATH,
            json=_request_body("First prompt"),
            headers={"x-semantic-cache-namespace": "alpha"},
        )
        client.post(
            CHAT_PATH,
            json=_request_body("Second prompt"),
            headers={"x-semantic-cache-namespace": "beta"},
        )

        stats = client.get("/admin/stats").json()
        assert stats["totals"]["entries"] == 2
        assert stats["embedding"]["provider"] == "hash"

        purged = client.post("/admin/purge", json={"namespace": "alpha"})
        assert purged.json() == {"deleted": 1}
        assert client.get("/admin/stats").json()["totals"]["entries"] == 1

        purged_all = client.post("/admin/purge")
        assert purged_all.json() == {"deleted": 1}
        assert client.get("/admin/stats").json()["totals"]["entries"] == 0


def test_ttl_expiry_through_proxy(
    settings: Settings,
    client_factory: Callable,
    completion_payload: Callable,
    tmp_path,
) -> None:
    now = [500.0]
    cache = CacheStore(tmp_path / "ttl-app.db", clock=lambda: now[0])
    ttl_settings = settings.model_copy(update={"ttl_seconds": 10})
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=completion_payload())

    try:
        with client_factory(ttl_settings, handler, cache=cache) as client:
            first = client.post(CHAT_PATH, json=_request_body("Cache me"))
            assert first.headers["x-semantic-cache"] == "miss"
            now[0] += 11
            second = client.post(CHAT_PATH, json=_request_body("Cache me"))
            assert second.headers["x-semantic-cache"] == "miss"
    finally:
        cache.close()

    assert len(calls) == 2


def test_cache_failure_is_fail_open(
    settings: Settings,
    client_factory: Callable,
    completion_payload: Callable,
) -> None:
    class BrokenEmbedder:
        name = "broken"
        dimensions = 8

        async def embed(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("embedding service down")

        async def embed_one(self, text: str) -> list[float]:
            raise RuntimeError("embedding service down")

    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=completion_payload())

    with client_factory(settings, handler, embedder=BrokenEmbedder()) as client:
        first = client.post(CHAT_PATH, json=_request_body("Hello"))
        second = client.post(CHAT_PATH, json=_request_body("Hello"))

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.headers["x-semantic-cache"] == "miss"
    assert second.headers["x-semantic-cache"] == "miss"
    assert len(calls) == 2


def test_health_and_root_endpoints(settings: Settings, client_factory: Callable) -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        return httpx.Response(200, json={})

    with client_factory(settings, handler) as client:
        root = client.get("/").json()
        health = client.get("/health/live")
        ready = client.get("/health/ready")

    assert root["name"] == "ai-semantic-cache"
    assert health.json() == {"status": "ok"}
    assert ready.json()["status"] == "ready"
    assert ready.json()["schema_version"] == 2
