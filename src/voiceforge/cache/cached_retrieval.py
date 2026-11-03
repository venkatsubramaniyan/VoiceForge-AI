import logging
import time
from collections.abc import Callable, Sequence
from typing import Protocol
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError
from redis.exceptions import RedisError

from voiceforge.cache.redis_cache import RedisSettings
from voiceforge.cache.retrieval_keys import (
    RetrievalCacheScope, build_retrieval_cache_key, normalize_question, validate_scope,
)
from voiceforge.rag.models import RetrievedEvidence

logger = logging.getLogger(__name__)
evidence_adapter = TypeAdapter(list[RetrievedEvidence])


class RetrievalSource(Protocol):
    def retrieve(
        self, question: str, authorized_principals: Sequence[str], top_k: int = 5,
    ) -> list[RetrievedEvidence]: ...


class RetrievalCache(Protocol):
    @property
    def settings(self) -> RedisSettings: ...
    def get(self, key: str) -> str | None: ...
    def delete(self, key: str) -> bool: ...
    def acquire_lock(self, key: str, token: str) -> bool: ...
    def release_lock(self, key: str, token: str) -> bool: ...
    def store_owned(self, key: str, value: str, token: str) -> bool: ...


class CachedRetrievalService:
    """Opt-in cache; the resolver must supply current trusted backend state.

    A scope dataclass is not proof of identity. Never expose this resolver as
    request fields. No production authorization/publication resolver exists yet.
    """

    def __init__(
        self, retrieval_service: RetrievalSource, cache_service: RetrievalCache,
        scope_resolver: Callable[[], RetrievalCacheScope],
    ):
        self.retrieval_service = retrieval_service
        self.cache_service = cache_service
        self.scope_resolver = scope_resolver

    def _current_scope(self) -> RetrievalCacheScope:
        scope = self.scope_resolver()
        if not isinstance(scope, RetrievalCacheScope):
            raise TypeError("Trusted resolver must return RetrievalCacheScope")
        validate_scope(scope)
        return scope

    def _check_scope(self, scope: RetrievalCacheScope) -> None:
        if self._current_scope() != scope:
            raise PermissionError("Authorization or publication state changed; retry")

    @staticmethod
    def _check_evidence(
        evidence: list[RetrievedEvidence], scope: RetrievalCacheScope, top_k: int,
    ) -> None:
        versions = dict(scope.published_versions)
        if len(evidence) > top_k or any(
            versions.get(item.document_id) != item.blob_version_id for item in evidence
        ):
            raise PermissionError("Evidence is outside the trusted published document scope")

    def _read(
        self, key: str, scope: RetrievalCacheScope, top_k: int,
    ) -> list[RetrievedEvidence] | None:
        try:
            cached_json = self.cache_service.get(key)
        except (RedisError, UnicodeError) as error:
            logger.warning("RAG_CACHE_READ_BYPASS: %s", type(error).__name__)
            return None
        if cached_json is None:
            return None
        try:
            evidence = evidence_adapter.validate_json(cached_json, strict=True)
        except ValidationError:
            logger.warning("RAG_CACHE_CORRUPT")
            try:
                self.cache_service.delete(key)
            except RedisError as error:
                logger.warning("RAG_CACHE_DELETE_BYPASS: %s", type(error).__name__)
            return None
        # Resolver/security errors deliberately stay outside availability catches.
        self._check_scope(scope)
        self._check_evidence(evidence, scope, top_k)
        logger.info("RAG_CACHE_HIT")
        return evidence

    def _source(
        self, question: str, top_k: int, scope: RetrievalCacheScope,
        key: str, token: str | None = None,
    ) -> list[RetrievedEvidence]:
        self._check_scope(scope)
        evidence = self.retrieval_service.retrieve(
            question=question, authorized_principals=scope.authorized_principals, top_k=top_k,
        )
        evidence = evidence_adapter.validate_python(evidence, strict=True)
        self._check_evidence(evidence, scope, top_k)
        self._check_scope(scope)
        if evidence and token is not None:
            payload = evidence_adapter.dump_json(evidence).decode("utf-8")
            try:
                if not self.cache_service.store_owned(key, payload, token):
                    logger.warning("RAG_CACHE_LEASE_LOST: result not cached")
            except RedisError as error:
                logger.warning("RAG_CACHE_WRITE_BYPASS: %s", type(error).__name__)
        self._check_scope(scope)
        return evidence

    def retrieve(self, question: str, top_k: int = 5) -> list[RetrievedEvidence]:
        started = time.perf_counter()
        try:
            question = normalize_question(question)
            scope = self._current_scope()
            key = build_retrieval_cache_key(question, scope, top_k)
            cached = self._read(key, scope, top_k)
            if cached is not None:
                return cached
            logger.info("RAG_CACHE_MISS_OR_BYPASS")
            token = uuid4().hex
            deadline = time.monotonic() + self.cache_service.settings.REDIS_LOCK_WAIT_SECONDS
            while True:
                self._check_scope(scope)
                try:
                    acquired = self.cache_service.acquire_lock(key, token)
                except RedisError as error:
                    logger.warning("RAG_CACHE_LOCK_BYPASS: %s", type(error).__name__)
                    return self._source(question, top_k, scope, key)
                if acquired:
                    try:
                        cached = self._read(key, scope, top_k)
                        if cached is not None:
                            result = cached
                        else:
                            result = self._source(question, top_k, scope, key, token)
                    finally:
                        try:
                            if not self.cache_service.release_lock(key, token):
                                logger.warning("RAG_CACHE_LOCK_NOT_OWNED")
                        except RedisError as error:
                            logger.warning("RAG_CACHE_RELEASE_BYPASS: %s", type(error).__name__)
                    self._check_scope(scope)
                    return result
                cached = self._read(key, scope, top_k)
                if cached is not None:
                    return cached
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    # Do not publish without ownership or wait indefinitely.
                    logger.warning("RAG_CACHE_WAIT_TIMEOUT: authorized source fallback")
                    return self._source(question, top_k, scope, key)
                time.sleep(min(self.cache_service.settings.REDIS_LOCK_POLL_SECONDS, remaining))
        finally:
            logger.info("RAG_RETRIEVAL_LATENCY_MS: %.3f", (time.perf_counter() - started) * 1000)
