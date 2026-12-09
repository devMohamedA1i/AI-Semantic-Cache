"""Cache store behaviour: CRUD, TTL, isolation, eviction, stats, concurrency."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from ai_semantic_cache.store import CacheStore


def _put(
    store: CacheStore,
    *,
    namespace: str = "demo",
    model: str = "model-a",
    prompt: str = "hello",
    fingerprint: str = "fp-1",
    embedding: list[float] | None = None,
    response: dict | None = None,
    ttl_seconds: float | None = None,
) -> int:
    return store.put(
        namespace=namespace,
        model=model,
        prompt_text=prompt,
        fingerprint=fingerprint,
        embedding=embedding if embedding is not None else [1.0, 0.0],
        response=response if response is not None else {"answer": prompt},
        ttl_seconds=ttl_seconds,
    )


def test_put_and_exact_lookup(store: CacheStore) -> None:
    entry_id = _put(store, response={"answer": "42"})

    result = store.lookup(namespace="demo", model="model-a", embedding=[1.0, 0.0], threshold=0.9)

    assert entry_id > 0
    assert result is not None
    assert result.similarity == pytest.approx(1.0)
    assert result.entry.id == entry_id
    assert result.entry.response == {"answer": "42"}
    assert result.entry.hit_count == 1
    assert result.entry.last_hit_at is not None
    assert result.age_seconds >= 0


def test_lookup_returns_none_below_threshold(store: CacheStore) -> None:
    _put(store, fingerprint="fp-x", embedding=[1.0, 0.0])

    assert (
        store.lookup(namespace="demo", model="model-a", embedding=[0.0, 1.0], threshold=0.5) is None
    )
    assert (
        store.lookup(namespace="demo", model="model-a", embedding=[0.8, 0.6], threshold=0.9) is None
    )
    boundary = store.lookup(namespace="demo", model="model-a", embedding=[0.8, 0.6], threshold=0.8)
    assert boundary is not None
    assert boundary.similarity == pytest.approx(0.8, abs=1e-6)


def test_ttl_expiry(store: CacheStore) -> None:
    now = [1_000.0]
    clocked = CacheStore(Path(store.path).with_name("ttl.db"), clock=lambda: now[0])
    try:
        _put(clocked, fingerprint="ttl", ttl_seconds=10)
        assert (
            clocked.lookup(namespace="demo", model="model-a", embedding=[1.0, 0.0], threshold=0.9)
            is not None
        )

        now[0] += 9
        assert (
            clocked.lookup(namespace="demo", model="model-a", embedding=[1.0, 0.0], threshold=0.9)
            is not None
        )

        now[0] += 1
        assert (
            clocked.lookup(namespace="demo", model="model-a", embedding=[1.0, 0.0], threshold=0.9)
            is None
        )
        assert clocked.purge_expired() == 1
    finally:
        clocked.close()


def test_ttl_none_never_expires(store: CacheStore) -> None:
    now = [5_000.0]
    clocked = CacheStore(Path(store.path).with_name("ttl-none.db"), clock=lambda: now[0])
    try:
        _put(clocked, fingerprint="forever", ttl_seconds=None)
        now[0] += 10_000_000
        result = clocked.lookup(
            namespace="demo", model="model-a", embedding=[1.0, 0.0], threshold=0.9
        )
        assert result is not None
    finally:
        clocked.close()


def test_namespace_isolation(store: CacheStore) -> None:
    _put(store, namespace="project-a", fingerprint="shared", embedding=[1.0, 0.0])

    assert (
        store.lookup(namespace="project-b", model="model-a", embedding=[1.0, 0.0], threshold=0.5)
        is None
    )
    assert (
        store.lookup(namespace="project-a", model="model-a", embedding=[1.0, 0.0], threshold=0.5)
        is not None
    )


def test_model_isolation(store: CacheStore) -> None:
    _put(store, model="model-a", fingerprint="same", embedding=[1.0, 0.0])

    assert (
        store.lookup(namespace="demo", model="model-b", embedding=[1.0, 0.0], threshold=0.5) is None
    )
    assert store.count() == 1

    _put(store, model="model-b", fingerprint="same", embedding=[1.0, 0.0])
    assert store.count() == 2


def test_exact_fingerprint_is_deduplicated(store: CacheStore) -> None:
    _put(store, fingerprint="same-fp", response={"answer": "first"})
    _put(store, fingerprint="same-fp", response={"answer": "second"})

    assert store.count() == 1
    result = store.lookup(namespace="demo", model="model-a", embedding=[1.0, 0.0], threshold=0.9)
    assert result is not None
    assert result.entry.response == {"answer": "second"}
    assert result.entry.hit_count == 1


def test_lru_evicts_oldest_entry(tmp_path) -> None:
    now = [100.0]
    cache = CacheStore(tmp_path / "lru.db", max_entries_per_namespace=2, clock=lambda: now[0])
    try:
        _put(cache, fingerprint="a", prompt="a", embedding=[1.0, 0.0])
        now[0] += 1
        _put(cache, fingerprint="b", prompt="b", embedding=[0.0, 1.0])
        now[0] += 1
        _put(cache, fingerprint="c", prompt="c", embedding=[0.7, 0.7])

        assert cache.count() == 2
        assert (
            cache.lookup(namespace="demo", model="model-a", embedding=[1.0, 0.0], threshold=0.99)
            is None
        )
        assert (
            cache.lookup(namespace="demo", model="model-a", embedding=[0.0, 1.0], threshold=0.99)
            is not None
        )
    finally:
        cache.close()


def test_lru_hit_protects_entry(tmp_path) -> None:
    now = [100.0]
    cache = CacheStore(tmp_path / "lru-hit.db", max_entries_per_namespace=2, clock=lambda: now[0])
    try:
        _put(cache, fingerprint="a", prompt="a", embedding=[1.0, 0.0])
        now[0] += 1
        _put(cache, fingerprint="b", prompt="b", embedding=[0.0, 1.0])
        now[0] += 1
        assert (
            cache.lookup(namespace="demo", model="model-a", embedding=[1.0, 0.0], threshold=0.99)
            is not None
        )
        now[0] += 1
        _put(cache, fingerprint="c", prompt="c", embedding=[0.7, 0.7])

        assert (
            cache.lookup(namespace="demo", model="model-a", embedding=[1.0, 0.0], threshold=0.99)
            is not None
        )
        assert (
            cache.lookup(namespace="demo", model="model-a", embedding=[0.0, 1.0], threshold=0.99)
            is None
        )
    finally:
        cache.close()


def test_namespace_override_max_entries(tmp_path) -> None:
    cache = CacheStore(tmp_path / "override.db", max_entries_per_namespace=10)
    try:
        cache.ensure_namespace("small", max_entries=1)
        _put(cache, namespace="small", fingerprint="one", embedding=[1.0, 0.0])
        _put(cache, namespace="small", fingerprint="two", embedding=[0.0, 1.0])
        assert cache.count(namespace="small") == 1
        assert cache.stats()["namespaces"][0]["max_entries"] == 1
    finally:
        cache.close()


def test_stats_reports_namespaces_models_and_hits(store: CacheStore) -> None:
    _put(store, namespace="alpha", model="m1", fingerprint="1", embedding=[1.0, 0.0])
    _put(store, namespace="alpha", model="m2", fingerprint="2", embedding=[0.0, 1.0])
    _put(store, namespace="beta", model="m1", fingerprint="3", embedding=[1.0, 0.0])
    store.lookup(namespace="alpha", model="m1", embedding=[1.0, 0.0], threshold=0.9)

    stats = store.stats()

    assert stats["schema_version"] == 2
    assert stats["totals"] == {
        "entries": 3,
        "hits": 1,
        "expired": 0,
        "namespaces": 2,
    }
    alpha = next(item for item in stats["namespaces"] if item["name"] == "alpha")
    assert alpha["entries"] == 2
    assert alpha["models"] == {"m1": 1, "m2": 1}


def test_purge_by_namespace_model_and_expiry(tmp_path) -> None:
    now = [200.0]
    cache = CacheStore(tmp_path / "purge.db", clock=lambda: now[0])
    try:
        _put(cache, namespace="a", model="m1", fingerprint="1", ttl_seconds=5)
        _put(cache, namespace="a", model="m2", fingerprint="2")
        _put(cache, namespace="b", model="m1", fingerprint="3")

        now[0] += 10
        assert cache.purge(expired_only=True) == 1
        assert cache.purge(namespace="a", model="m2") == 1
        assert cache.count() == 1
        assert cache.purge(namespace="missing") == 0
        assert cache.purge() == 1
        assert cache.count() == 0
    finally:
        cache.close()


def test_embeddings_are_normalised_float32_blobs(store: CacheStore) -> None:
    _put(store, fingerprint="norm", embedding=[3.0, 4.0])

    with sqlite3.connect(store.path) as connection:
        row = connection.execute("SELECT embedding, embedding_dim FROM cache_entries").fetchone()
    vector = np.frombuffer(row[0], dtype="<f4")
    assert vector.dtype == np.dtype("<f4")
    assert row[1] == 2
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0)
    assert vector.tolist() == pytest.approx([0.6, 0.8])


@pytest.mark.parametrize("bad", [[0.0, 0.0], [float("nan"), 1.0], []])
def test_invalid_embeddings_are_rejected(store: CacheStore, bad: list[float]) -> None:
    with pytest.raises(ValueError):
        _put(store, fingerprint="bad", embedding=bad)


def test_concurrent_writes_and_reads_are_safe(tmp_path) -> None:
    cache = CacheStore(tmp_path / "threads.db", max_entries_per_namespace=10_000)
    try:

        def writer(worker: int) -> None:
            for index in range(10):
                _put(
                    cache,
                    fingerprint=f"{worker}-{index}",
                    embedding=[1.0, float(index) + 1.0],
                )

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(writer, range(8)))

        assert cache.count() == 80
        result = cache.lookup(
            namespace="demo", model="model-a", embedding=[1.0, 1.0], threshold=0.9
        )
        assert result is not None
    finally:
        cache.close()
