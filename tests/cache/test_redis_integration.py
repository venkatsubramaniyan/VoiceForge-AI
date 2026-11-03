import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from uuid import uuid4

import pytest

from voiceforge.cache.cached_retrieval import CachedRetrievalService
from voiceforge.cache.redis_cache import RedisCacheService
from voiceforge.cache.retrieval_keys import build_retrieval_cache_key

QUESTION = "What is my hospitalization coverage?"


@pytest.fixture
def real_cache(request, resolver):
    if not request.config.getoption("--run-cache-redis"):
        pytest.skip("Explicit --run-cache-redis required for real Redis integration")
    cache = RedisCacheService()
    resolver.current = replace(resolver.current, tenant_id="redis-fixture-" + uuid4().hex)
    original = resolver.current
    assert cache.client.ping()
    try:
        yield cache
    finally:
        try:
            cache.invalidate_scope(original)
            cache.invalidate_scope(resolver.current)
        finally:
            cache.close()


def test_real_redis_set_get_ttl_delete(real_cache, resolver):
    key = build_retrieval_cache_key(QUESTION, resolver.current)
    assert real_cache.set(key, "fixture", ttl_seconds=1)
    assert real_cache.get(key) == "fixture"
    assert 0 < real_cache.client.pttl(key) <= 1000
    time.sleep(1.05)
    assert real_cache.get(key) is None
    assert real_cache.set(key, "fixture")
    assert real_cache.delete(key)
    assert real_cache.get(key) is None


def test_real_lock_expiration_ownership_and_fenced_write(real_cache, resolver):
    real_cache.settings = real_cache.settings.model_copy(update={"REDIS_LOCK_TTL_SECONDS": 1})
    key = build_retrieval_cache_key(QUESTION, resolver.current)
    try:
        assert real_cache.acquire_lock(key, "old")
        assert not real_cache.acquire_lock(key, "new")
        assert real_cache.client.pexpire(real_cache.lock_key(key), 1)
        time.sleep(0.02)
        assert real_cache.acquire_lock(key, "new")
        assert not real_cache.release_lock(key, "old")
        assert not real_cache.store_owned(key, "stale", "old")
        assert real_cache.store_owned(key, "current", "new")
        assert real_cache.get(key) == "current"
        assert real_cache.release_lock(key, "new")
    finally:
        real_cache.release_lock(key, "old")
        real_cache.release_lock(key, "new")


def test_real_redis_concurrent_cache_aside(real_cache, resolver, retrieval):
    retrieval.delay = 0.15
    service = CachedRetrievalService(retrieval, real_cache, resolver)
    barrier = threading.Barrier(6)

    def run(_):
        barrier.wait(timeout=5)
        return service.retrieve(QUESTION)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run, range(6)))
    assert retrieval.call_count == 1
    assert all(result == retrieval.evidence for result in results)
    key = build_retrieval_cache_key(QUESTION, resolver.current)
    assert real_cache.client.ttl(key) > 0
    assert real_cache.client.get(real_cache.lock_key(key)) is None


def test_real_redis_roundtrip_latency(real_cache, resolver, retrieval, capsys):
    retrieval.delay = 0.02
    service = CachedRetrievalService(retrieval, real_cache, resolver)
    started = time.perf_counter()
    original = service.retrieve(QUESTION)
    miss_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    restored = service.retrieve(QUESTION)
    hit_ms = (time.perf_counter() - started) * 1000
    assert restored == original
    assert retrieval.call_count == 1
    assert miss_ms > 0 and hit_ms > 0
    with capsys.disabled():
        print("REDIS_FIXTURE_RESULT " + json.dumps({
            "miss_ms": round(miss_ms, 3), "hit_ms": round(hit_ms, 3),
            "source": "simulated 20ms; real Redis; NOT live Azure",
        }))


def test_retired_scope_cleanup_duplicate_delayed_events(real_cache, resolver, retrieval):
    service = CachedRetrievalService(retrieval, real_cache, resolver)
    original = resolver.current
    first = service.retrieve(QUESTION)
    old_key = build_retrieval_cache_key(QUESTION, original)
    # A rejected ingestion leaves the authoritative fixture snapshot unchanged.
    assert service.retrieve(QUESTION) == first
    assert retrieval.call_count == 1
    resolver.current = replace(
        original, publication_revision="pub_v2", published_versions=(("policy_101", "v2"),),
    )
    retrieval.evidence[0].blob_version_id = "v2"
    updated = service.retrieve(QUESTION)
    new_key = build_retrieval_cache_key(QUESTION, resolver.current)
    assert updated[0].blob_version_id == "v2"
    assert retrieval.call_count == 2
    assert real_cache.invalidate_scope(original) == 1
    assert real_cache.get(old_key) is None
    assert real_cache.invalidate_scope(original) == 0
    assert real_cache.get(new_key) is not None
    assert service.retrieve(QUESTION) == updated
    assert retrieval.call_count == 2
