from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError
from redis.exceptions import TimeoutError as RedisTimeoutError

from voiceforge.cache.redis_cache import RedisCacheService, RedisSettings


@pytest.mark.parametrize("changes", [
    {"REDIS_CACHE_TTL_SECONDS": 0}, {"REDIS_SOCKET_TIMEOUT_SECONDS": 0},
    {"REDIS_LOCK_TTL_SECONDS": 0}, {"REDIS_LOCK_TTL_SECONDS": 0.0001},
    {"REDIS_LOCK_WAIT_SECONDS": -1}, {"REDIS_LOCK_POLL_SECONDS": 0},
    {"REDIS_SOCKET_TIMEOUT_SECONDS": float("inf")}, {"REDIS_DB": -1},
])
def test_invalid_settings_rejected(changes):
    with pytest.raises(ValidationError):
        RedisSettings(_env_file=None, **changes)


def test_client_has_connect_timeout_no_retries_and_optional_tls():
    settings = RedisSettings(
        _env_file=None, REDIS_SOCKET_TIMEOUT_SECONDS=0.25,
        REDIS_SSL=True, REDIS_USERNAME="fixture", REDIS_PASSWORD="fixture-secret",
    )
    with patch("voiceforge.cache.redis_cache.redis.Redis") as constructor:
        cache = RedisCacheService(settings)
        kwargs = constructor.call_args.kwargs
        assert kwargs["socket_timeout"] == 0.25
        assert kwargs["socket_connect_timeout"] == 0.25
        assert kwargs["ssl"] is True
        assert kwargs["password"] == "fixture-secret"
        assert kwargs["retry"].get_retries() == 0
        cache.close()
        constructor.return_value.close.assert_called_once()


def test_set_ttl_validation_and_delete():
    with patch("voiceforge.cache.redis_cache.redis.Redis") as constructor:
        cache = RedisCacheService(RedisSettings(_env_file=None, REDIS_CACHE_TTL_SECONDS=90))
        client = constructor.return_value
        assert cache.set("key", "value")
        client.set.assert_called_once_with("key", "value", ex=90)
        with pytest.raises(ValueError):
            cache.set("key", "value", ttl_seconds=0)
        client.delete.return_value = 1
        assert cache.delete("key")


def test_read_timeout_uses_authorized_source(service, cache, retrieval, monkeypatch):
    monkeypatch.setattr(cache, "get", Mock(side_effect=RedisTimeoutError("fixture timeout")))
    assert service.retrieve("policy coverage") == retrieval.evidence
    assert retrieval.call_count == 1


def test_read_decode_failure_uses_authorized_source(service, cache, retrieval, monkeypatch):
    monkeypatch.setattr(
        cache, "get", Mock(side_effect=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid")),
    )
    assert service.retrieve("policy coverage") == retrieval.evidence
    assert retrieval.call_count == 1


def test_cleanup_failure_is_reported(resolver):
    with patch("voiceforge.cache.redis_cache.redis.Redis") as constructor:
        cache = RedisCacheService(RedisSettings(_env_file=None))
        constructor.return_value.scan_iter.side_effect = RedisTimeoutError("cleanup failed")
        with pytest.raises(RedisTimeoutError):
            cache.invalidate_scope(resolver.current)
