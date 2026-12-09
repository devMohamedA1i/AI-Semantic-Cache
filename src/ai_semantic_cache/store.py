"""Thread-safe SQLite-backed semantic cache.

The store keeps one SQLite connection per thread, enables WAL mode, and applies
versioned schema migrations on startup. Embeddings are persisted as normalised
little-endian float32 BLOBs; similarity search runs in numpy after fetching the
candidate rows for a namespace/model pair.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ai_semantic_cache.vectors import to_normalized_float32

SCHEMA_VERSION = 2

MIGRATIONS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (
        1,
        (
            """
            CREATE TABLE namespaces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                created_at REAL NOT NULL
            )
            """,
            """
            CREATE TABLE cache_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                namespace_id INTEGER NOT NULL REFERENCES namespaces(id) ON DELETE CASCADE,
                fingerprint TEXT NOT NULL,
                model TEXT NOT NULL,
                embedding BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL,
                response_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                last_hit_at REAL,
                hit_count INTEGER NOT NULL DEFAULT 0,
                expires_at REAL,
                UNIQUE (namespace_id, model, fingerprint)
            )
            """,
            "CREATE INDEX idx_cache_entries_lookup ON cache_entries(namespace_id, model)",
            "CREATE INDEX idx_cache_entries_lru ON cache_entries(namespace_id, last_hit_at)",
        ),
    ),
    (
        2,
        (
            "ALTER TABLE namespaces ADD COLUMN max_entries INTEGER",
            "ALTER TABLE cache_entries ADD COLUMN prompt_text TEXT NOT NULL DEFAULT ''",
        ),
    ),
)


@dataclass(frozen=True)
class CacheEntry:
    """A cached response and its metadata."""

    id: int
    namespace: str
    model: str
    fingerprint: str
    prompt_text: str
    embedding: np.ndarray
    response: dict[str, Any]
    created_at: float
    last_hit_at: float | None
    hit_count: int
    expires_at: float | None


@dataclass(frozen=True)
class LookupResult:
    """A successful similarity lookup."""

    entry: CacheEntry
    similarity: float
    age_seconds: float


def apply_migrations(
    connection: sqlite3.Connection,
    *,
    clock: Callable[[], float] = time.time,
    target_version: int = SCHEMA_VERSION,
) -> int:
    """Apply pending migrations up to ``target_version`` and return the version."""

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at REAL NOT NULL
        )
        """
    )
    applied = {
        int(row[0])
        for row in connection.execute("SELECT version FROM schema_migrations").fetchall()
    }
    current = max(applied, default=0)
    if current >= target_version:
        connection.execute(f"PRAGMA user_version = {current}")
        return current

    for version, statements in MIGRATIONS:
        if version in applied:
            continue
        if version > target_version:
            break
        try:
            if not connection.in_transaction:
                connection.execute("BEGIN IMMEDIATE")
            for statement in statements:
                connection.execute(statement)
            connection.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (version, clock()),
            )
            connection.execute(f"PRAGMA user_version = {version}")
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
    return max(
        (int(row[0]) for row in connection.execute("SELECT version FROM schema_migrations")),
        default=0,
    )


class CacheStore:
    """SQLite semantic cache with TTL, LRU eviction, and stats."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_entries_per_namespace: int = 10_000,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if max_entries_per_namespace < 1:
            raise ValueError("max_entries_per_namespace must be at least 1")
        self.path = Path(path).expanduser()
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._default_max_entries = max_entries_per_namespace
        self._clock = clock
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        self._closed = False
        connection = self._conn()
        self.schema_version = apply_migrations(connection, clock=clock)

    # ------------------------------------------------------------------
    # Connection and transaction handling
    # ------------------------------------------------------------------
    def _new_connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            str(self.path),
            timeout=30.0,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        connection.isolation_level = None
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        with self._lock:
            if self._closed:
                connection.close()
                raise RuntimeError("cache store is closed")
            self._connections.append(connection)
        return connection

    def _conn(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = self._new_connection()
            self._local.connection = connection
        return connection

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._conn()
        depth = getattr(self._local, "transaction_depth", 0)
        if depth == 0:
            connection.execute("BEGIN IMMEDIATE")
        self._local.transaction_depth = depth + 1
        try:
            yield connection
        except BaseException:
            self._local.transaction_depth = depth
            if depth == 0:
                connection.execute("ROLLBACK")
            raise
        else:
            self._local.transaction_depth = depth
            if depth == 0:
                connection.execute("COMMIT")

    def close(self) -> None:
        """Close every connection opened by this store."""

        with self._lock:
            connections, self._connections = self._connections, []
            self._closed = True
            self._local = threading.local()
        for connection in connections:
            with suppress(sqlite3.Error):
                connection.close()

    # ------------------------------------------------------------------
    # Namespaces
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_namespace(name: str) -> str:
        cleaned = (name or "").strip()
        if not cleaned:
            raise ValueError("namespace must not be empty")
        if len(cleaned) > 255:
            raise ValueError("namespace must be 255 characters or fewer")
        return cleaned

    def ensure_namespace(self, name: str, *, max_entries: int | None = None) -> int:
        """Create a namespace if needed and return its id."""

        cleaned = self._validate_namespace(name)
        if max_entries is not None and max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        with self._transaction() as connection:
            connection.execute(
                """
                INSERT INTO namespaces (name, created_at, max_entries) VALUES (?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    max_entries = COALESCE(excluded.max_entries, namespaces.max_entries)
                """,
                (cleaned, self._clock(), max_entries),
            )
            row = connection.execute(
                "SELECT id FROM namespaces WHERE name = ?", (cleaned,)
            ).fetchone()
        if row is None:  # pragma: no cover - defensive; the upsert always leaves a row
            raise RuntimeError("failed to create namespace")
        return int(row["id"])

    def namespace_names(self) -> list[str]:
        rows = self._conn().execute("SELECT name FROM namespaces ORDER BY name").fetchall()
        return [str(row["name"]) for row in rows]

    # ------------------------------------------------------------------
    # Cache operations
    # ------------------------------------------------------------------
    def put(
        self,
        *,
        namespace: str,
        model: str,
        prompt_text: str,
        fingerprint: str,
        embedding: Sequence[float] | np.ndarray,
        response: dict[str, Any],
        ttl_seconds: float | None = None,
    ) -> int:
        """Insert or refresh an entry and return its row id.

        Exact ``(namespace, model, fingerprint)`` tuples update the existing row
        instead of creating duplicates. The write also evicts least-recently-used
        entries when the namespace exceeds its configured maximum.
        """

        if not model:
            raise ValueError("model must not be empty")
        if not fingerprint:
            raise ValueError("fingerprint must not be empty")
        if not isinstance(response, dict):
            raise TypeError("response must be a JSON object")
        if ttl_seconds is not None and ttl_seconds < 0:
            raise ValueError("ttl_seconds must be non-negative")
        vector = to_normalized_float32(embedding)
        blob = vector.astype("<f4", copy=False).tobytes()
        response_json = json.dumps(response, separators=(",", ":"), allow_nan=False)
        now = self._clock()
        expires_at = now + ttl_seconds if ttl_seconds else None

        with self._transaction() as connection:
            namespace_id = self.ensure_namespace(namespace)
            connection.execute(
                """
                INSERT INTO cache_entries (
                    namespace_id, fingerprint, model, prompt_text, embedding,
                    embedding_dim, response_json, created_at, last_hit_at,
                    hit_count, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, ?)
                ON CONFLICT(namespace_id, model, fingerprint) DO UPDATE SET
                    prompt_text = excluded.prompt_text,
                    embedding = excluded.embedding,
                    embedding_dim = excluded.embedding_dim,
                    response_json = excluded.response_json,
                    created_at = excluded.created_at,
                    last_hit_at = NULL,
                    hit_count = 0,
                    expires_at = excluded.expires_at
                """,
                (
                    namespace_id,
                    fingerprint,
                    model,
                    prompt_text,
                    blob,
                    int(vector.size),
                    response_json,
                    now,
                    expires_at,
                ),
            )
            row = connection.execute(
                """
                SELECT id FROM cache_entries
                WHERE namespace_id = ? AND model = ? AND fingerprint = ?
                """,
                (namespace_id, model, fingerprint),
            ).fetchone()
            self._evict(connection, namespace_id, now)
        if row is None:  # pragma: no cover - defensive; the upsert always leaves a row
            raise RuntimeError("failed to store cache entry")
        return int(row["id"])

    def _evict(self, connection: sqlite3.Connection, namespace_id: int, now: float) -> int:
        row = connection.execute(
            "SELECT max_entries FROM namespaces WHERE id = ?", (namespace_id,)
        ).fetchone()
        limit = row["max_entries"] if row and row["max_entries"] is not None else None
        if limit is None:
            limit = self._default_max_entries
        count = connection.execute(
            "SELECT COUNT(*) AS total FROM cache_entries WHERE namespace_id = ?",
            (namespace_id,),
        ).fetchone()["total"]
        overflow = int(count) - int(limit)
        if overflow <= 0:
            return 0
        rows = connection.execute(
            """
            SELECT id FROM cache_entries
            WHERE namespace_id = ?
            ORDER BY
                CASE WHEN expires_at IS NOT NULL AND expires_at <= ? THEN 0 ELSE 1 END,
                COALESCE(last_hit_at, created_at) ASC,
                id ASC
            LIMIT ?
            """,
            (namespace_id, now, overflow),
        ).fetchall()
        ids = [int(candidate["id"]) for candidate in rows]
        if ids:
            qmarks = ",".join("?" for _ in ids)
            connection.execute(
                f"DELETE FROM cache_entries WHERE id IN ({qmarks})",
                ids,
            )
        return len(ids)

    def lookup(
        self,
        *,
        namespace: str,
        model: str,
        embedding: Sequence[float] | np.ndarray,
        threshold: float,
        now: float | None = None,
        touch: bool = True,
    ) -> LookupResult | None:
        """Return the nearest non-expired entry at or above ``threshold``."""

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        query = to_normalized_float32(embedding)
        timestamp = self._clock() if now is None else now
        connection = self._conn()

        namespace_row = connection.execute(
            "SELECT id, name FROM namespaces WHERE name = ?", (namespace,)
        ).fetchone()
        if namespace_row is None:
            return None

        rows = connection.execute(
            """
            SELECT id, fingerprint, prompt_text, embedding, embedding_dim,
                   response_json, created_at, last_hit_at, hit_count, expires_at
            FROM cache_entries
            WHERE namespace_id = ? AND model = ?
              AND (expires_at IS NULL OR expires_at > ?)
            """,
            (int(namespace_row["id"]), model, timestamp),
        ).fetchall()
        if not rows:
            return None

        candidates: list[tuple[sqlite3.Row, np.ndarray]] = []
        for row in rows:
            vector = np.frombuffer(row["embedding"], dtype="<f4")
            if vector.size != int(row["embedding_dim"]) or vector.size != query.size:
                continue
            candidates.append((row, vector.astype(np.float32, copy=True)))
        if not candidates:
            return None

        matrix = np.vstack([candidate for _, candidate in candidates])
        similarities = matrix @ query
        best_index = int(np.argmax(similarities))
        similarity = float(np.clip(similarities[best_index], -1.0, 1.0))
        if similarity < threshold:
            return None

        row, _ = candidates[best_index]
        hit_count = int(row["hit_count"])
        last_hit_at = row["last_hit_at"]
        if touch:
            connection.execute(
                """
                UPDATE cache_entries
                SET hit_count = hit_count + 1, last_hit_at = ?
                WHERE id = ?
                """,
                (timestamp, int(row["id"])),
            )
            hit_count += 1
            last_hit_at = timestamp

        entry = CacheEntry(
            id=int(row["id"]),
            namespace=str(namespace_row["name"]),
            model=model,
            fingerprint=str(row["fingerprint"]),
            prompt_text=str(row["prompt_text"]),
            embedding=np.frombuffer(row["embedding"], dtype="<f4").copy(),
            response=json.loads(row["response_json"]),
            created_at=float(row["created_at"]),
            last_hit_at=float(last_hit_at) if last_hit_at is not None else None,
            hit_count=hit_count,
            expires_at=float(row["expires_at"]) if row["expires_at"] is not None else None,
        )
        return LookupResult(
            entry=entry,
            similarity=similarity,
            age_seconds=max(0.0, timestamp - entry.created_at),
        )

    def count(self, *, namespace: str | None = None, model: str | None = None) -> int:
        """Count entries, optionally filtered by namespace and model."""

        clauses: list[str] = []
        params: list[Any] = []
        if namespace is not None:
            clauses.append("namespace_id = (SELECT id FROM namespaces WHERE name = ?)")
            params.append(namespace)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        row = (
            self._conn()
            .execute(f"SELECT COUNT(*) AS total FROM cache_entries{where}", params)
            .fetchone()
        )
        return int(row["total"])

    def purge(
        self,
        *,
        namespace: str | None = None,
        model: str | None = None,
        expired_only: bool = False,
        now: float | None = None,
    ) -> int:
        """Delete entries matching the filters and return the number removed."""

        timestamp = self._clock() if now is None else now
        clauses: list[str] = []
        params: list[Any] = []
        if namespace is not None:
            namespace_row = (
                self._conn()
                .execute("SELECT id FROM namespaces WHERE name = ?", (namespace,))
                .fetchone()
            )
            if namespace_row is None:
                return 0
            clauses.append("namespace_id = ?")
            params.append(int(namespace_row["id"]))
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        if expired_only:
            clauses.append("(expires_at IS NOT NULL AND expires_at <= ?)")
            params.append(timestamp)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        cursor = self._conn().execute(f"DELETE FROM cache_entries{where}", params)
        return max(0, cursor.rowcount)

    def purge_expired(self, *, now: float | None = None) -> int:
        """Delete all expired entries and return the number removed."""

        return self.purge(expired_only=True, now=now)

    def ping(self) -> bool:
        """Return True when the database answers a trivial query."""

        row = self._conn().execute("SELECT 1 AS ok").fetchone()
        return bool(row and row["ok"] == 1)

    def stats(self, *, now: float | None = None) -> dict[str, Any]:
        """Return per-namespace and aggregate cache statistics."""

        timestamp = self._clock() if now is None else now
        connection = self._conn()
        namespaces = []
        rows = connection.execute(
            """
            SELECT n.id, n.name, n.max_entries,
                   COUNT(e.id) AS entries,
                   COALESCE(SUM(e.hit_count), 0) AS hits,
                   COALESCE(SUM(
                       CASE WHEN e.expires_at IS NOT NULL AND e.expires_at <= ?
                       THEN 1 ELSE 0 END
                   ), 0) AS expired
            FROM namespaces AS n
            LEFT JOIN cache_entries AS e ON e.namespace_id = n.id
            GROUP BY n.id
            ORDER BY n.name
            """,
            (timestamp,),
        ).fetchall()
        for row in rows:
            models = {
                str(model_row["model"]): int(model_row["total"])
                for model_row in connection.execute(
                    """
                    SELECT model, COUNT(*) AS total
                    FROM cache_entries WHERE namespace_id = ?
                    GROUP BY model ORDER BY model
                    """,
                    (int(row["id"]),),
                ).fetchall()
            }
            namespaces.append(
                {
                    "name": str(row["name"]),
                    "entries": int(row["entries"]),
                    "hits": int(row["hits"]),
                    "expired": int(row["expired"]),
                    "max_entries": int(row["max_entries"])
                    if row["max_entries"] is not None
                    else self._default_max_entries,
                    "models": models,
                }
            )

        totals = {
            "entries": sum(item["entries"] for item in namespaces),
            "hits": sum(item["hits"] for item in namespaces),
            "expired": sum(item["expired"] for item in namespaces),
            "namespaces": len(namespaces),
        }
        return {
            "schema_version": self.schema_version,
            "database": str(self.path),
            "namespaces": namespaces,
            "totals": totals,
        }
