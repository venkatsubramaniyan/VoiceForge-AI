import threading
import time
from collections.abc import Sequence

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from voiceforge.cache.cached_retrieval import CachedRetrievalService
from voiceforge.cache.redis_cache import RedisSettings
from voiceforge.cache.retrieval_keys import RetrievalCacheScope
from voiceforge.rag.models import RetrievedEvidence


def pytest_addoption(parser):
    parser.addoption("--run-cache-redis", action="store_true", help="Run real configured Redis tests")
    parser.addoption(
        "--run-cache-live", action="store_true",
        help="Run isolated real Azure Search/OpenAI + Redis fixture test (incurs API usage)",
    )


class FakeRedisCache:
    """Thread-safe simulator; real Redis commands are tested separately."""

    def __init__(self):
        self.settings = RedisSettings(
            _env_file=None, REDIS_LOCK_WAIT_SECONDS=0.5,
            REDIS_LOCK_POLL_SECONDS=0.005, REDIS_LOCK_TTL_SECONDS=1,
        )
        self.data: dict[str, str] = {}
        self.locks: dict[str, tuple[str, float]] = {}
        self.mutex = threading.Lock()
        self.available = True
        self.write_failure = False
        self.release_failure = False

    def _available(self):
        if not self.available:
            raise RedisConnectionError("Simulated Redis outage")

    def get(self, key: str) -> str | None:
        self._available()
        with self.mutex:
            return self.data.get(key)

    def delete(self, key: str) -> bool:
        self._available()
        with self.mutex:
            return self.data.pop(key, None) is not None

    def acquire_lock(self, key: str, token: str) -> bool:
        self._available()
        with self.mutex:
            current = self.locks.get(key)
            if current is not None and current[1] > time.monotonic():
                return False
            self.locks[key] = (token, time.monotonic() + self.settings.REDIS_LOCK_TTL_SECONDS)
            return True

    def release_lock(self, key: str, token: str) -> bool:
        self._available()
        if self.release_failure:
            raise RedisConnectionError("Simulated release failure")
        with self.mutex:
            current = self.locks.get(key)
            if current is None or current[0] != token or current[1] <= time.monotonic():
                return False
            del self.locks[key]
            return True

    def store_owned(self, key: str, value: str, token: str) -> bool:
        self._available()
        if self.write_failure:
            raise RedisConnectionError("Simulated write failure")
        with self.mutex:
            current = self.locks.get(key)
            if current is None or current[0] != token or current[1] <= time.monotonic():
                return False
            self.data[key] = value
            return True


class FakeRetrievalService:
    def __init__(self):
        self.call_count = 0
        self.mutex = threading.Lock()
        self.delay = 0
        self.error: Exception | None = None
        self.last_principals: tuple[str, ...] = ()
        self.evidence = [RetrievedEvidence(
            chunk_id="chunk_001", document_id="policy_101",
            document_name="health_policy.pdf", blob_version_id="v1",
            page_numbers=[2], content="Hospitalization coverage is 5 lakh.",
        )]

    def retrieve(
        self, question: str, authorized_principals: Sequence[str], top_k: int = 5,
    ) -> list[RetrievedEvidence]:
        with self.mutex:
            self.call_count += 1
            self.last_principals = tuple(authorized_principals)
        time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return [item.model_copy(deep=True) for item in self.evidence]


class FakeScopeResolver:
    def __init__(self):
        self.current = RetrievalCacheScope(
            tenant_id="tenant_1", customer_id="customer_1", policy_id="policy_101",
            authorization_revision="auth_v1", publication_revision="pub_v1",
            authorized_principals=("customer_1",), source_id="fixture-index",
            published_versions=(("policy_101", "v1"),),
        )

    def __call__(self) -> RetrievalCacheScope:
        return self.current


@pytest.fixture
def cache():
    return FakeRedisCache()


@pytest.fixture
def retrieval():
    return FakeRetrievalService()


@pytest.fixture
def resolver():
    return FakeScopeResolver()


@pytest.fixture
def service(cache, retrieval, resolver):
    return CachedRetrievalService(retrieval, cache, resolver)
