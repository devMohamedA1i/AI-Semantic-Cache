"""Settings loading and validation tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ai_semantic_cache.config import Settings


def test_environment_variables_override_defaults(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SEMANTIC_CACHE_CACHE_DB_PATH", str(tmp_path / "env.db"))
    monkeypatch.setenv("SEMANTIC_CACHE_SIMILARITY_THRESHOLD", "0.87")
    monkeypatch.setenv("SEMANTIC_CACHE_EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("SEMANTIC_CACHE_TTL_SECONDS", "120")

    settings = Settings(_env_file=None)

    assert settings.cache_db_path == tmp_path / "env.db"
    assert settings.similarity_threshold == pytest.approx(0.87)
    assert settings.embedding_provider == "hash"
    assert settings.ttl_seconds == 120


@pytest.mark.parametrize("value", ["-0.1", "1.1", "not-a-number"])
def test_invalid_threshold_is_rejected(monkeypatch, value: str) -> None:
    monkeypatch.setenv("SEMANTIC_CACHE_SIMILARITY_THRESHOLD", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_ttl_zero_disables_expiry(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SEMANTIC_CACHE_CACHE_DB_PATH", str(tmp_path / "zero.db"))
    monkeypatch.setenv("SEMANTIC_CACHE_TTL_SECONDS", "0")
    settings = Settings(_env_file=None)
    assert settings.ttl_seconds == 0


def test_defaults_are_offline_friendly(tmp_path) -> None:
    settings = Settings(_env_file=None, cache_db_path=tmp_path / "defaults.db")
    assert settings.embedding_provider == "hash"
    assert settings.similarity_threshold == pytest.approx(0.93)
    assert settings.port == 8080
    assert settings.proxy_api_key is None
