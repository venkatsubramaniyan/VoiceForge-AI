import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from voiceforge.cache.retrieval_keys import build_retrieval_cache_key

QUESTION = "What is my hospitalization coverage?"


def test_json_round_trip_and_mutation_isolation(service, cache, retrieval):
    original = service.retrieve(QUESTION)
    payload = json.loads(next(iter(cache.data.values())))
    assert payload == [item.model_dump() for item in original]
    original[0].content = "Caller mutation"
    hit = service.retrieve(QUESTION)
    assert hit == retrieval.evidence
    assert retrieval.call_count == 1


def test_equivalent_whitespace_hits_cache(service, retrieval):
    first = service.retrieve(QUESTION)
    assert service.retrieve("  What is my   hospitalization coverage?  ") == first
    assert retrieval.call_count == 1


def test_case_and_top_k_are_distinct(service, retrieval):
    service.retrieve(QUESTION)
    service.retrieve(QUESTION.lower())
    service.retrieve(QUESTION, top_k=2)
    assert retrieval.call_count == 3


@pytest.mark.parametrize("payload", [
    "{broken", "null", "{}", '[{"chunk_id":"incomplete"}]',
    '[{"chunk_id":4}]', '["not evidence"]',
])
def test_corrupt_entry_is_repaired(service, cache, retrieval, resolver, payload):
    key = build_retrieval_cache_key(QUESTION, resolver.current)
    cache.data[key] = payload
    assert service.retrieve(QUESTION) == retrieval.evidence
    assert cache.data[key] != payload
    assert service.retrieve(QUESTION) == retrieval.evidence
    assert retrieval.call_count == 1


@pytest.mark.parametrize("failure", ["write_failure", "release_failure"])
def test_write_and_release_failures_preserve_source(service, cache, retrieval, failure):
    setattr(cache, failure, True)
    assert service.retrieve(QUESTION) == retrieval.evidence
    assert retrieval.call_count == 1
    if failure == "write_failure":
        assert not cache.data


@pytest.mark.parametrize("error", [PermissionError("denied"), RuntimeError("source failed")])
def test_source_errors_are_not_cached(service, cache, retrieval, error):
    retrieval.error = error
    with pytest.raises(type(error)):
        service.retrieve(QUESTION)
    assert not cache.data
    assert not cache.locks


def test_empty_evidence_is_not_cached(service, cache, retrieval):
    retrieval.evidence = []
    assert service.retrieve(QUESTION) == []
    assert not cache.data
    assert not cache.locks


def test_concurrent_misses_call_source_once(service, cache, retrieval):
    retrieval.delay = 0.1
    barrier = threading.Barrier(6)

    def run(_):
        barrier.wait(timeout=5)
        return service.retrieve(QUESTION)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run, range(6)))
    assert retrieval.call_count == 1
    assert all(result == retrieval.evidence for result in results)
    assert len(cache.data) == 1
    assert not cache.locks


def test_wait_is_bounded_and_fallback_does_not_write(service, cache, retrieval, resolver):
    cache.settings = cache.settings.model_copy(update={"REDIS_LOCK_WAIT_SECONDS": 0.02})
    key = build_retrieval_cache_key(QUESTION, resolver.current)
    assert cache.acquire_lock(key, "other")
    start = time.monotonic()
    assert service.retrieve(QUESTION) == retrieval.evidence
    assert time.monotonic() - start < 0.5
    assert not cache.data
    assert cache.release_lock(key, "other")


def test_expired_owner_cannot_write_or_release_successor(cache, resolver):
    key = build_retrieval_cache_key(QUESTION, resolver.current)
    assert cache.acquire_lock(key, "old")
    cache.locks[key] = ("old", time.monotonic() - 1)
    assert cache.acquire_lock(key, "new")
    assert not cache.store_owned(key, "old payload", "old")
    assert not cache.release_lock(key, "old")
    assert cache.store_owned(key, "new payload", "new")
    assert cache.get(key) == "new payload"
    assert cache.release_lock(key, "new")


def test_slow_expired_owner_does_not_overwrite_newer_result(service, cache, retrieval, resolver):
    entered = threading.Event()
    resume = threading.Event()
    calls = 0
    counter_lock = threading.Lock()

    def source(**kwargs):
        nonlocal calls
        with counter_lock:
            calls += 1
            number = calls
        evidence = [item.model_copy(deep=True) for item in retrieval.evidence]
        evidence[0].content = f"Authorized result {number}"
        if number == 1:
            entered.set()
            assert resume.wait(timeout=5)
        return evidence

    retrieval.retrieve = source
    key = build_retrieval_cache_key(QUESTION, resolver.current)
    with ThreadPoolExecutor(max_workers=2) as pool:
        old = pool.submit(service.retrieve, QUESTION)
        try:
            assert entered.wait(timeout=5)
            with cache.mutex:
                token, _ = cache.locks[key]
                cache.locks[key] = (token, time.monotonic() - 1)
            new = pool.submit(service.retrieve, QUESTION).result(timeout=5)
        finally:
            resume.set()
        assert old.result(timeout=5)[0].content == "Authorized result 1"
    assert new[0].content == "Authorized result 2"
    assert service.retrieve(QUESTION) == new
    assert calls == 2


def test_scope_change_while_waiting_fails_closed(service, cache, retrieval, resolver):
    key = build_retrieval_cache_key(QUESTION, resolver.current)
    cache.acquire_lock(key, "other")
    original = cache.acquire_lock

    def changing_lock(key, token):
        resolver.current = replace(resolver.current, publication_revision="pub_v2")
        return original(key, token)

    cache.acquire_lock = changing_lock
    with pytest.raises(PermissionError):
        service.retrieve(QUESTION)
    assert retrieval.call_count == 0


@pytest.mark.parametrize("question,top_k", [("", 5), (" ", 5), ("q", 0), ("q", 51), ("q", True)])
def test_invalid_query_does_not_touch_source(service, cache, retrieval, question, top_k):
    with pytest.raises(ValueError):
        service.retrieve(question, top_k)
    assert retrieval.call_count == 0
    assert not cache.data
