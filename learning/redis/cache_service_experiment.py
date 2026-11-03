
import time

from voiceforge.cache.redis_cache import RedisCacheService


CACHE_KEY = "voiceforge:learning:policy:101"


def fetch_policy_from_source() -> str:
    """Simulate an expensive backend retrieval."""
    print("Fetching from original source...")
    time.sleep(2)
    return "Hospitalization coverage details"


def get_policy(cache: RedisCacheService) -> str:
    cached = cache.get(CACHE_KEY)

    if cached is not None:
        print("CACHE HIT")
        return cached

    print("CACHE MISS")

    value = fetch_policy_from_source()
    cache.set(CACHE_KEY, value)

    return value


def main() -> None:
    cache = RedisCacheService()

    try:
        # Ensure the first request starts with an empty cache.
        cache.delete(CACHE_KEY)

        print("\n--- FIRST REQUEST ---")
        start = time.perf_counter()
        print("Result:", get_policy(cache))
        print("Elapsed:", round(time.perf_counter() - start, 3), "seconds")

        print("\n--- SECOND REQUEST ---")
        start = time.perf_counter()
        print("Result:", get_policy(cache))
        print("Elapsed:", round(time.perf_counter() - start, 3), "seconds")

    finally:
        cache.close()


if __name__ == "__main__":
    main()
