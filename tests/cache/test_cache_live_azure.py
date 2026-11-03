"""Opt-in isolated fixture, NOT a production identity/publication integration."""

import hashlib
import json
import time
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch
from uuid import uuid4

import pytest
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from azure.search.documents import SearchClient
from dotenv import dotenv_values
from openai import OpenAI
from redis.exceptions import ConnectionError as RedisConnectionError

from voiceforge.cache.cached_retrieval import CachedRetrievalService
from voiceforge.cache.redis_cache import RedisCacheService
from voiceforge.cache.retrieval_keys import RetrievalCacheScope, build_retrieval_cache_key
from voiceforge.memory.runtime import project_root
from voiceforge.rag.models import RetrievedEvidence
from voiceforge.rag.retrieval import AzureSearchRetrievalService


class CountingSource:
    def __init__(self, source: AzureSearchRetrievalService):
        self.source = source
        self.calls = 0

    def retrieve(
        self, question: str, authorized_principals: Sequence[str], top_k: int = 5,
    ) -> list[RetrievedEvidence]:
        self.calls += 1
        return self.source.retrieve(question, authorized_principals, top_k)


def test_live_azure_search_cache_roundtrip(request, capsys):
    if not request.config.getoption("--run-cache-live"):
        pytest.skip("Explicit --run-cache-live and approved .env fixtures required")
    values = dotenv_values(project_root() / ".env")

    def required(name: str) -> str:
        value = values.get(name)
        if not value or not value.strip():
            pytest.fail(f"Missing live fixture setting: {name}")
        return value.strip()

    principals = json.loads(required("MEMORY_TEST_PRINCIPALS_JSON"))
    assert isinstance(principals, list) and principals, "Approved operator principals required"
    assert all(isinstance(item, str) and item.strip() for item in principals)
    tenant = required("MEMORY_TEST_TENANT_ID")
    customer = required("MEMORY_TEST_CUSTOMER_ID")
    # Synthetic test question only; optionally supplied by the operator in .env.
    question = values.get("CACHE_LIVE_QUESTION") or "What is my hospitalization coverage?"
    endpoint = required("AZURE_OPENAI_ENDPOINT").split("/openai/")[0].rstrip("/")
    search_endpoint = required("AZURE_SEARCH_ENDPOINT")
    index = required("AZURE_SEARCH_INDEX_NAME")
    deployment = required("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    timeout = float(values.get("MEMORY_TIMEOUT_SECONDS") or "60")
    fixture_id = uuid4().hex

    with ExitStack() as stack:
        credential = stack.enter_context(DefaultAzureCredential())
        provider = get_bearer_token_provider(
            credential, "https://cognitiveservices.azure.com/.default",
        )
        embeddings = stack.enter_context(OpenAI(
            base_url=endpoint + "/openai/v1/", api_key=provider,
            timeout=timeout, max_retries=0,
        ))
        search = stack.enter_context(SearchClient(
            endpoint=search_endpoint, index_name=index, credential=credential,
            connection_timeout=timeout, read_timeout=timeout, retry_total=0,
        ))
        cache = RedisCacheService()
        stack.callback(cache.close)
        assert cache.client.ping(), "Live integration requires real Redis"
        source = AzureSearchRetrievalService(search, embeddings, deployment)
        # Observed fixture snapshot, not an authoritative publication registry.
        snapshot = source.retrieve(question, principals)
        assert snapshot, "No documents visible to the approved fixture principals"
        versions: dict[str, str] = {}
        for item in snapshot:
            assert versions.setdefault(item.document_id, item.blob_version_id) == item.blob_version_id
        scope = RetrievalCacheScope(
            tenant_id=tenant, customer_id=customer, policy_id="isolated-fixture-" + fixture_id,
            authorization_revision="fixture-auth-" + fixture_id,
            publication_revision="fixture-pub-" + fixture_id,
            authorized_principals=tuple(principals),
            source_id=hashlib.sha256(
                json.dumps([search_endpoint, index, endpoint, deployment, 3072]).encode()
            ).hexdigest(),
            published_versions=tuple(sorted(versions.items())),
        )
        stack.callback(cache.invalidate_scope, scope)
        counted = CountingSource(source)
        service = CachedRetrievalService(counted, cache, lambda: scope)
        key = build_retrieval_cache_key(question, scope)
        assert cache.get(key) is None
        started = time.perf_counter()
        original = service.retrieve(question)
        miss_ms = (time.perf_counter() - started) * 1000
        assert original
        assert counted.calls == 1
        assert cache.get(key) is not None
        assert cache.client.ttl(key) > 0
        started = time.perf_counter()
        restored = service.retrieve("  " + question + "  ")
        hit_ms = (time.perf_counter() - started) * 1000
        assert original == restored
        assert counted.calls == 1, "Cache hit must not invoke Search or embeddings again"
        with (
            patch.object(cache, "get", side_effect=RedisConnectionError("Injected outage")),
            patch.object(cache, "acquire_lock", side_effect=RedisConnectionError("Injected outage")),
        ):
            fallback = service.retrieve(question)
        assert fallback
        assert counted.calls == 2
        assert all(versions[item.document_id] == item.blob_version_id for item in fallback)
        denied = replace(scope, authorized_principals=())
        with pytest.raises(PermissionError):
            CachedRetrievalService(counted, cache, lambda: denied).retrieve(question)
        assert counted.calls == 2
        # Never print evidence, credentials, endpoints, or identities.
        with capsys.disabled():
            print("CACHE_LIVE_RESULT " + json.dumps({
                "miss_ms": round(miss_ms, 3), "hit_ms": round(hit_ms, 3),
                "evidence_count": len(original), "wrapper_source_calls": counted.calls,
                "fixture_snapshot_source_calls": 1, "redis_outage": "injected; real Azure fallback",
            }))
