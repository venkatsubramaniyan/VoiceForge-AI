
import hashlib
import json
import re
from dataclasses import dataclass

from voiceforge.rag.acl import build_acl_filter


@dataclass(frozen=True)
class RetrievalCacheScope:
    tenant_id: str
    customer_id: str
    policy_id: str
    authorization_revision: str
    publication_revision: str
    authorized_principals: tuple[str, ...]
    source_id: str
    published_versions: tuple[tuple[str, str], ...]


def validate_scope(scope: RetrievalCacheScope) -> None:
    """Validate metadata supplied by a trusted backend, not authenticate it."""
    for field_name in (
        "tenant_id", "customer_id", "policy_id", "authorization_revision",
        "publication_revision", "source_id",
    ):
        value = getattr(scope, field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid {field_name}")
    if not isinstance(scope.authorized_principals, tuple):
        raise ValueError("Principals must be an immutable tuple")
    build_acl_filter(scope.authorized_principals)
    if not isinstance(scope.published_versions, tuple) or not scope.published_versions:
        raise PermissionError("Trusted published document versions are required")
    documents = set()
    for pair in scope.published_versions:
        if (
            not isinstance(pair, tuple) or len(pair) != 2
            or any(not isinstance(value, str) or not value.strip() for value in pair)
        ):
            raise ValueError("Invalid published document version")
        if pair[0] in documents:
            raise ValueError("Duplicate published document")
        documents.add(pair[0])


def _digest(payload: object) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def retrieval_cache_prefix(scope: RetrievalCacheScope) -> str:
    """An exact retired-scope namespace, also usable for physical cleanup."""
    validate_scope(scope)
    isolation = _digest([scope.tenant_id, scope.customer_id, scope.policy_id, scope.source_id])
    revision = _digest([
        scope.authorization_revision, scope.publication_revision,
        build_acl_filter(scope.authorized_principals), sorted(scope.published_versions),
    ])
    return f"voiceforge:rag:retrieval:v2:{isolation}:{revision}:"


def normalize_question(question: str) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty")
    # Preserve case: policy identifiers may be case-sensitive.
    return re.sub(r"\s+", " ", question.strip())


def build_retrieval_cache_key(
    question: str,
    scope: RetrievalCacheScope,
    top_k: int = 5,
) -> str:
    normalized_question = normalize_question(question)
    if type(top_k) is not int or not 1 <= top_k <= 50:
        raise ValueError("top_k must be between 1 and 50")
    return retrieval_cache_prefix(scope) + _digest([normalized_question, top_k])
