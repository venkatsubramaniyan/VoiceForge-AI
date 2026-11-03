
import hashlib
import re
from dataclasses import dataclass

from voiceforge.cache.redis_cache import RedisCacheService


@dataclass(frozen=True)
class AuthorizedContext:
    tenant_id: str
    customer_id: str
    policy_id: str
    document_version: str
    permission_scope: str


# Simulated trusted contexts.
# In production, these values must come from verified
# authentication, authorization, and policy metadata.
CUSTOMER_A = AuthorizedContext(
    tenant_id="tenant_1",
    customer_id="customer_a",
    policy_id="policy_101",
    document_version="v1",
    permission_scope="policy_read",
)

CUSTOMER_B = AuthorizedContext(
    tenant_id="tenant_1",
    customer_id="customer_b",
    policy_id="policy_202",
    document_version="v1",
    permission_scope="policy_read",
)

CUSTOMER_C = AuthorizedContext(
    tenant_id="tenant_2",
    customer_id="customer_c",
    policy_id="policy_303",
    document_version="v1",
    permission_scope="policy_read",
)


POLICY_DATA = {
    ("tenant_1", "customer_a", "policy_101"): "Coverage: 5 lakh",
    ("tenant_1", "customer_b", "policy_202"): "Coverage: 10 lakh",
    ("tenant_2", "customer_c", "policy_303"): "Coverage: 20 lakh",
}


def cache_key(context: AuthorizedContext, question: str) -> str:
    normalized_question = re.sub(
        r"\s+", " ", question.strip()
    ).casefold()

    digest = hashlib.sha256(
        normalized_question.encode("utf-8")
    ).hexdigest()

    return (
        f"voiceforge:learning:auth:"
        f"{context.tenant_id}:"
        f"{context.customer_id}:"
        f"{context.policy_id}:"
        f"{context.permission_scope}:"
        f"{context.document_version}:"
        f"{digest}"
    )


def fetch_authorized_policy(
    context: AuthorizedContext,
) -> str:
    identity = (
        context.tenant_id,
        context.customer_id,
        context.policy_id,
    )

    if context.permission_scope != "policy_read":
        raise PermissionError("Policy read permission required")

    if identity not in POLICY_DATA:
        raise PermissionError("Customer cannot access this policy")

    print("AUTHORIZED SOURCE RETRIEVAL")
    return POLICY_DATA[identity]


def get_coverage(
    cache: RedisCacheService,
    context: AuthorizedContext,
    question: str,
) -> str:
    # Learning-only authorization check.
    # A production cache hit must also pass live authorization.
    identity = (
        context.tenant_id,
        context.customer_id,
        context.policy_id,
    )

    if (
        context.permission_scope != "policy_read"
        or identity not in POLICY_DATA
    ):
        raise PermissionError("Policy access denied")

    key = cache_key(context, question)

    cached = cache.get(key)

    if cached is not None:
        print("CACHE HIT")
        return cached

    print("CACHE MISS")

    answer = fetch_authorized_policy(context)
    cache.set(key, answer)

    return answer


def main() -> None:
    cache = RedisCacheService()

    question = "What is my hospitalization coverage?"

    contexts = [
        CUSTOMER_A,
        CUSTOMER_B,
        CUSTOMER_C,
    ]

    try:
        for context in contexts:
            cache.delete(cache_key(context, question))

        for context in contexts:
            print(f"\n--- {context.customer_id.upper()} ---")
            answer = get_coverage(cache, context, question)
            print("Answer:", answer)

        print("\n--- REPEAT CUSTOMER A ---")
        print("Answer:", get_coverage(cache, CUSTOMER_A, question))

        print("\n--- UNAUTHORIZED ACCESS TEST ---")

        unauthorized = AuthorizedContext(
            tenant_id="tenant_1",
            customer_id="customer_b",
            policy_id="policy_101",
            document_version="v1",
            permission_scope="policy_read",
        )

        try:
            get_coverage(cache, unauthorized, question)
        except PermissionError as error:
            print("ACCESS DENIED:", error)

    finally:
        cache.close()


if __name__ == "__main__":
    main()
