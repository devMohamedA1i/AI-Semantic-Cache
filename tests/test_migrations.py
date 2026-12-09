"""Schema creation, migration, and WAL-mode tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ai_semantic_cache.store import SCHEMA_VERSION, CacheStore, apply_migrations


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {
        str(row["name"]) for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
    }


def test_fresh_database_is_fully_migrated(tmp_path) -> None:
    path = tmp_path / "fresh.db"
    store = CacheStore(path)
    store.close()

    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        versions = [
            int(row["version"])
            for row in connection.execute("SELECT version FROM schema_migrations").fetchall()
        ]
        user_version = connection.execute("PRAGMA user_version").fetchone()[0]
        journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        namespace_columns = _columns(connection, "namespaces")
        entry_columns = _columns(connection, "cache_entries")

    assert versions == [1, 2]
    assert user_version == SCHEMA_VERSION
    assert journal_mode == "wal"
    assert "max_entries" in namespace_columns
    assert {"prompt_text", "embedding", "response_json", "expires_at"} <= entry_columns


def test_existing_v1_database_upgrades_without_data_loss(tmp_path) -> None:
    path = tmp_path / "legacy.db"
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.isolation_level = None
    try:
        assert apply_migrations(connection, target_version=1) == 1
        connection.execute(
            "INSERT INTO namespaces (name, created_at) VALUES (?, ?)",
            ("legacy", 123.0),
        )
        connection.execute(
            """
            INSERT INTO cache_entries (
                namespace_id, fingerprint, model, embedding, embedding_dim,
                response_json, created_at, hit_count
            ) VALUES (1, ?, ?, ?, 2, ?, ?, 0)
            """,
            ("legacy-fp", "m1", b"\x00\x00\x80?\x00\x00\x00\x00", '{"old":true}', 100.0),
        )
    finally:
        connection.close()

    store = CacheStore(path)
    try:
        assert store.schema_version == SCHEMA_VERSION
        result = store.lookup(namespace="legacy", model="m1", embedding=[1.0, 0.0], threshold=0.99)
        assert result is not None
        assert result.entry.response == {"old": True}
        assert result.entry.prompt_text == ""
        assert store.stats()["namespaces"][0]["name"] == "legacy"

        store.put(
            namespace="legacy",
            model="m1",
            prompt_text="new prompt",
            fingerprint="new-fp",
            embedding=[0.0, 1.0],
            response={"new": True},
        )
        assert store.count(namespace="legacy") == 2
    finally:
        store.close()


def test_migrations_are_idempotent(tmp_path) -> None:
    path: Path = tmp_path / "reopen.db"
    first = CacheStore(path)
    first.close()
    second = CacheStore(path)
    second.close()

    with sqlite3.connect(path) as connection:
        count = connection.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0]
    assert count == SCHEMA_VERSION
