
from pathlib import Path

import redis
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from voiceforge.cache.retrieval_keys import RetrievalCacheScope, retrieval_cache_prefix


RELEASE_LOCK_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""

STORE_OWNED_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('SET', KEYS[2], ARGV[2], 'EX', ARGV[3])
end
return false
"""


class RedisSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[3] / ".env",
        extra="ignore",
        allow_inf_nan=False,
    )

    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = Field(default=6379, ge=1, le=65535)
    REDIS_DB: int = Field(default=0, ge=0)
    REDIS_CACHE_TTL_SECONDS: int = Field(default=3600, gt=0)
    REDIS_SOCKET_TIMEOUT_SECONDS: float = Field(default=5, gt=0)
    REDIS_LOCK_TTL_SECONDS: float = Field(default=30, gt=0)
    REDIS_LOCK_WAIT_SECONDS: float = Field(default=1, ge=0)
    REDIS_LOCK_POLL_SECONDS: float = Field(default=0.05, gt=0)
    REDIS_USERNAME: str | None = None
    REDIS_PASSWORD: SecretStr | None = None
    REDIS_SSL: bool = False

    @model_validator(mode="after")
    def valid_lock_ttl(self):
        if self.REDIS_LOCK_TTL_SECONDS < 0.001:
            raise ValueError("Redis lock TTL must be at least one millisecond")
        return self


class RedisCacheService:
    def __init__(self, settings: RedisSettings | None = None):
        self.settings = settings if settings is not None else RedisSettings()

        self.client = redis.Redis(
            host=self.settings.REDIS_HOST,
            port=self.settings.REDIS_PORT,
            db=self.settings.REDIS_DB,
            decode_responses=True,
            socket_timeout=self.settings.REDIS_SOCKET_TIMEOUT_SECONDS,
            socket_connect_timeout=self.settings.REDIS_SOCKET_TIMEOUT_SECONDS,
            username=self.settings.REDIS_USERNAME,
            password=(
                self.settings.REDIS_PASSWORD.get_secret_value()
                if self.settings.REDIS_PASSWORD is not None else None
            ),
            ssl=self.settings.REDIS_SSL,
            retry=redis.retry.Retry(redis.backoff.NoBackoff(), 0),
        )

    def get(self, key: str) -> str | None:
        value = self.client.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError("Expected a text cache entry")
        return value

    def set(
        self,
        key: str,
        value: str,
        ttl_seconds: int | None = None,
    ) -> bool:
        ttl = (
            ttl_seconds
            if ttl_seconds is not None
            else self.settings.REDIS_CACHE_TTL_SECONDS
        )

        if ttl <= 0:
            raise ValueError("Cache TTL must be positive")

        return bool(self.client.set(key, value, ex=ttl))

    def delete(self, key: str) -> bool:
        return self.client.delete(key) > 0

    @staticmethod
    def lock_key(key: str) -> str:
        return key.replace("voiceforge:rag:retrieval:", "voiceforge:rag:lock:", 1)

    def acquire_lock(self, key: str, token: str) -> bool:
        return bool(self.client.set(
            self.lock_key(key), token, nx=True,
            px=int(self.settings.REDIS_LOCK_TTL_SECONDS * 1000),
        ))

    def release_lock(self, key: str, token: str) -> bool:
        return bool(self.client.eval(RELEASE_LOCK_SCRIPT, 1, self.lock_key(key), token))

    def store_owned(self, key: str, value: str, token: str) -> bool:
        """Expired owners must never overwrite a newer owner's evidence."""
        return bool(self.client.eval(
            STORE_OWNED_SCRIPT, 2, self.lock_key(key), key,
            token, value, self.settings.REDIS_CACHE_TTL_SECONDS,
        ))

    def invalidate_scope(self, retired_scope: RetrievalCacheScope) -> int:
        """Idempotent physical cleanup only; never updates authoritative revisions."""
        deleted = 0
        prefix = retrieval_cache_prefix(retired_scope)
        for key in self.client.scan_iter(match=prefix + "*", count=100):
            deleted += self.client.delete(key)
        return deleted

    def close(self) -> None:
        self.client.close()
