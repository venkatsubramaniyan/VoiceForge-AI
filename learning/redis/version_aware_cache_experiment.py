
from voiceforge.cache.redis_cache import RedisCacheService


POLICY_ID = "101"
TENANT_ID = "tenant_demo"
CUSTOMER_ID = "customer_demo"


def cache_key(version: str) -> str:
    return (
        f"voiceforge:demo:{TENANT_ID}:{CUSTOMER_ID}:"
        f"policy:{POLICY_ID}:{version}:coverage"
    )


def get_coverage(
    cache: RedisCacheService,
    version: str,
    source_text: str,
) -> str:
    key = cache_key(version)

    cached = cache.get(key)

    if cached is not None:
        print(f"CACHE HIT: {version}")
        return cached

    print(f"CACHE MISS: {version}")

    # Simulates retrieving the published document version.
    result = source_text

    cache.set(key, result)

    return result


def main() -> None:
    cache = RedisCacheService()

    try:
        v1_key = cache_key("v1")
        v2_key = cache_key("v2")

        cache.delete(v1_key)
        cache.delete(v2_key)

        print("\n--- FIRST REQUEST: VERSION 1 ---")
        result = get_coverage(
            cache,
            "v1",
            "Hospitalization coverage: 5 lakh",
        )
        print("Answer:", result)

        print("\n--- REPEATED REQUEST: VERSION 1 ---")
        result = get_coverage(
            cache,
            "v1",
            "Hospitalization coverage: 5 lakh",
        )
        print("Answer:", result)

        print("\n--- NEW VERSION 2 PUBLISHED ---")
        result = get_coverage(
            cache,
            "v2",
            "Hospitalization coverage: 10 lakh",
        )
        print("Answer:", result)

        print("\n--- VERIFY OLD CACHE ENTRY ---")
        print("Version 1 still stored:", cache.get(v1_key) is not None)
        print("Version 2 stored:", cache.get(v2_key) is not None)

    finally:
        cache.close()


if __name__ == "__main__":
    main()
