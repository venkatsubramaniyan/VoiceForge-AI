from dataclasses import replace

import pytest

QUESTION = "What is my hospitalization coverage?"


def test_redis_outage_falls_back_to_source(service, cache, retrieval):
    cache.available = False
    result = service.retrieve(QUESTION)
    assert result[0].content == "Hospitalization coverage is 5 lakh."
    assert retrieval.call_count == 1
    assert not cache.data


def test_authorization_revision_invalidates_cache_lookup(service, cache, retrieval, resolver):
    service.retrieve(QUESTION)
    resolver.current = replace(resolver.current, authorization_revision="auth_v2")
    service.retrieve(QUESTION)
    assert retrieval.call_count == 2
    assert len(cache.data) == 2


def test_publication_revision_invalidates_cache_lookup(service, cache, retrieval, resolver):
    service.retrieve(QUESTION)
    resolver.current = replace(resolver.current, publication_revision="pub_v2")
    service.retrieve(QUESTION)
    assert retrieval.call_count == 2
    assert len(cache.data) == 2


def test_missing_authorization_fails_closed(service, cache, retrieval, resolver):
    resolver.current = replace(resolver.current, authorized_principals=())
    with pytest.raises(PermissionError):
        service.retrieve(QUESTION)
    assert retrieval.call_count == 0
    assert len(cache.data) == 0


@pytest.mark.parametrize("changes", [
    {"tenant_id": "tenant_2"}, {"customer_id": "customer_2"}, {"policy_id": "policy_2"},
    {"authorized_principals": ("customer_2",)}, {"source_id": "other-index"},
])
def test_scope_isolation(service, cache, retrieval, resolver, changes):
    service.retrieve(QUESTION)
    resolver.current = replace(resolver.current, **changes)
    service.retrieve(QUESTION)
    assert retrieval.call_count == 2
    assert len(cache.data) == 2


@pytest.mark.parametrize("changes", [
    {"authorization_revision": ""}, {"publication_revision": ""},
    {"tenant_id": ""}, {"customer_id": ""}, {"policy_id": ""}, {"source_id": ""},
    {"authorized_principals": ("",)}, {"authorized_principals": ("   ",)},
    {"published_versions": ()},
    {"published_versions": (("policy_101", "v1"), ("policy_101", "v2"))},
])
def test_invalid_trusted_metadata_fails_closed(service, cache, retrieval, resolver, changes):
    resolver.current = replace(resolver.current, **changes)
    with pytest.raises((ValueError, PermissionError)):
        service.retrieve(QUESTION)
    assert retrieval.call_count == 0
    assert not cache.data


def test_missing_resolver_state_fails_closed(service, cache, retrieval, monkeypatch):
    monkeypatch.setattr(service, "scope_resolver", lambda: None)
    with pytest.raises(TypeError):
        service.retrieve(QUESTION)
    assert retrieval.call_count == 0
    assert not cache.data


@pytest.mark.parametrize("error", [PermissionError("revoked"), ValueError("metadata unavailable")])
def test_resolver_error_on_cache_hit_never_becomes_source_fallback(
    service, cache, retrieval, resolver, error,
):
    service.retrieve(QUESTION)
    calls = 0

    def failing_resolver():
        nonlocal calls
        calls += 1
        if calls > 1:
            raise error
        return resolver.current

    service.scope_resolver = failing_resolver
    with pytest.raises(type(error)):
        service.retrieve(QUESTION)
    assert retrieval.call_count == 1


def test_scope_change_during_retrieval_does_not_return_or_cache(
    service, cache, retrieval, resolver,
):
    original = retrieval.retrieve

    def changing_source(**kwargs):
        result = original(**kwargs)
        resolver.current = replace(resolver.current, authorization_revision="revoked")
        return result

    retrieval.retrieve = changing_source
    with pytest.raises(PermissionError):
        service.retrieve(QUESTION)
    assert not cache.data
    assert not cache.locks


def test_new_publication_rejects_old_source_versions(service, cache, retrieval, resolver):
    service.retrieve(QUESTION)
    resolver.current = replace(
        resolver.current, publication_revision="pub_v2",
        published_versions=(("policy_101", "v2"),),
    )
    with pytest.raises(PermissionError):
        service.retrieve(QUESTION)
    assert retrieval.call_count == 2
    assert len(cache.data) == 1


def test_deleted_or_unapproved_document_is_rejected(service, cache, retrieval):
    retrieval.evidence[0].document_id = "unapproved-policy"
    with pytest.raises(PermissionError):
        service.retrieve(QUESTION)
    assert not cache.data


def test_valid_but_wrong_version_cache_fails_closed(service, cache, retrieval):
    service.retrieve(QUESTION)
    key = next(iter(cache.data))
    cache.data[key] = cache.data[key].replace('"v1"', '"v0"')
    with pytest.raises(PermissionError):
        service.retrieve(QUESTION)
    assert retrieval.call_count == 1


def test_scope_change_on_cache_hit_fails_closed(service, retrieval, resolver):
    service.retrieve(QUESTION)
    original = resolver.current
    calls = 0

    def changing_resolver():
        nonlocal calls
        calls += 1
        return original if calls == 1 else replace(original, authorization_revision="revoked")

    service.scope_resolver = changing_resolver
    with pytest.raises(PermissionError):
        service.retrieve(QUESTION)
    assert retrieval.call_count == 1


def test_revocation_during_lock_release_fails_closed(service, cache, resolver):
    original_release = cache.release_lock

    def changing_release(key, token):
        resolver.current = replace(resolver.current, authorization_revision="revoked")
        return original_release(key, token)

    cache.release_lock = changing_release
    with pytest.raises(PermissionError):
        service.retrieve(QUESTION)
