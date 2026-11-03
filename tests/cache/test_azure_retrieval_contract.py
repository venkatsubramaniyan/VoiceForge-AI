"""Real retrieval implementation with mocked SDK transports, not live Azure."""

from unittest.mock import Mock

import pytest
from azure.search.documents import SearchClient
from openai import OpenAI

from voiceforge.cache.cached_retrieval import CachedRetrievalService
from voiceforge.rag.acl import build_acl_filter
from voiceforge.rag.retrieval import AzureSearchRetrievalService


@pytest.mark.parametrize("redis_available", [True, False])
def test_cache_preserves_real_retrieval_hybrid_acl_contract(
    cache, resolver, retrieval, redis_available,
):
    search = Mock(spec=SearchClient)
    embeddings = Mock(spec=OpenAI)
    embeddings.embeddings.create.return_value = Mock(
        data=[Mock(embedding=[0.1] * 3072)],
    )
    search.search.return_value = [item.model_dump() for item in retrieval.evidence]
    source = AzureSearchRetrievalService(search, embeddings, "fixture-embedding-deployment")
    cache.available = redis_available
    service = CachedRetrievalService(source, cache, resolver)
    first = service.retrieve("coverage question")
    second = service.retrieve("coverage question")
    assert first == second == retrieval.evidence
    calls = 1 if redis_available else 2
    assert search.search.call_count == calls
    assert embeddings.embeddings.create.call_count == calls
    kwargs = search.search.call_args.kwargs
    assert kwargs["filter"] == build_acl_filter(resolver.current.authorized_principals)
    assert kwargs["vector_filter_mode"] == "preFilter"
    assert kwargs["search_text"] == "coverage question"
    assert kwargs["search_fields"] == ["content"]
    assert kwargs["top"] == 5
    vector_query = kwargs["vector_queries"][0]
    assert vector_query.fields == "content_vector"
    assert vector_query.k_nearest_neighbors == 10
    assert vector_query.vector == [0.1] * 3072
    assert embeddings.embeddings.create.call_args.kwargs == {
        "model": "fixture-embedding-deployment", "input": "coverage question",
        "dimensions": 3072,
    }


def test_empty_acl_fails_before_embedding_or_search():
    search = Mock(spec=SearchClient)
    embeddings = Mock(spec=OpenAI)
    source = AzureSearchRetrievalService(search, embeddings, "fixture-deployment")
    with pytest.raises(PermissionError):
        source.retrieve("coverage question", ())
    embeddings.embeddings.create.assert_not_called()
    search.search.assert_not_called()
