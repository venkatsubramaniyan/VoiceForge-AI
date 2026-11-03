
import time

from voiceforge.cache.redis_cache import RedisCacheService


CACHE_KEY = "voiceforge:learning:latency"


def get_answer(cache: RedisCacheService) -> None:
    request_start = time.perf_counter()

    lookup_start = time.perf_counter()
    cached = cache.get(CACHE_KEY)
    lookup_ms = (time.perf_counter() - lookup_start) * 1000

    if cached is not None:
        print("CACHE HIT")
        answer = cached
    else:
        print("CACHE MISS")
        time.sleep(0.5)  # Simulated source retrieval
        answer = "Insurance policy information"
        cache.set(CACHE_KEY, answer)

    total_ms = (time.perf_counter() - request_start) * 1000

    print("Answer:", answer)
    print(f"Redis lookup: {lookup_ms:.2f} ms")
    print(f"Total request: {total_ms:.2f} ms")


def main() -> None:
    cache = RedisCacheService()

    try:
        cache.delete(CACHE_KEY)

        print("\n--- FIRST REQUEST ---")
        get_answer(cache)

        print("\n--- SECOND REQUEST ---")
        get_answer(cache)

    finally:
        cache.close()


if __name__ == "__main__":
    main()
