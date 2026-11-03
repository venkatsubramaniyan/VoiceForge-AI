
from voiceforge.cache.redis_cache import RedisCacheService


TENANT_ID = "tenant_demo"
POLICY_ID = "101"


class DocumentRegistry:
    """Simulated trusted document publication registry."""

    def __init__(self):
        self.active_version = "v1"
        self.documents = {
            "v1": "Hospitalization coverage: 5 lakh",
        }

    def publish(self, version: str, content: str, validated: bool):
        if not validated:
            print(f"Publication rejected: {version}")
            return False

        self.documents[version] = content
        self.active_version = version
        print(f"Published: {version}")
        return True


def cache_key(version: str) -> str:
    return f"voiceforge:demo:{TENANT_ID}:policy:{POLICY_ID}:{version}"


def get_coverage(cache: RedisCacheService, registry: DocumentRegistry):
    version = registry.active_version
    key = cache_key(version)

    cached = cache.get(key)

    if cached is not None:
        print(f"CACHE HIT [{version}]")
        return cached

    print(f"CACHE MISS [{version}]")

    result = registry.documents[version]
    cache.set(key, result)

    return result


def invalidate_old_version(cache: RedisCacheService, version: str):
    deleted = cache.delete(cache_key(version))
    print(f"Old cache invalidated [{version}]: {deleted}")


def main():
    cache = RedisCacheService()
    registry = DocumentRegistry()

    try:
        cache.delete(cache_key("v1"))
        cache.delete(cache_key("v2"))

        print("\n--- INITIAL REQUEST ---")
        print(get_coverage(cache, registry))

        print("\n--- V2 PROCESSING FAILED ---")
        registry.publish(
            "v2",
            "Hospitalization coverage: 10 lakh",
            validated=False,
        )
        print(get_coverage(cache, registry))

        print("\n--- V2 VALIDATED AND PUBLISHED ---")
        previous_version = registry.active_version

        published = registry.publish(
            "v2",
            "Hospitalization coverage: 10 lakh",
            validated=True,
        )

        if published:
            invalidate_old_version(cache, previous_version)

        print("\n--- CUSTOMER REQUEST AFTER PUBLICATION ---")
        print(get_coverage(cache, registry))

        print("\n--- FINAL CACHE STATE ---")
        print("v1 exists:", cache.get(cache_key("v1")) is not None)
        print("v2 exists:", cache.get(cache_key("v2")) is not None)

    finally:
        cache.close()


if __name__ == "__main__":
    main()
