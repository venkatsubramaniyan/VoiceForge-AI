
import redis

from voiceforge.cache.redis_cache import RedisCacheService


CACHE_KEY = "voiceforge:learning:failure-test"


def fetch_from_source() -> str:
    """Simulate authorized Azure AI Search retrieval."""
    print("Fetching directly from original source...")
    return "Hospitalization coverage: 10 lakh"


def get_policy(cache: RedisCacheService) -> str:
    try:
        cached = cache.get(CACHE_KEY)

        if cached is not None:
            print("CACHE HIT")
            return cached

        print("CACHE MISS")

    except redis.exceptions.RedisError as error:
        print(f"Redis read unavailable: {type(error).__name__}")

    # This represents the normal authorized retrieval path.
    result = fetch_from_source()

    try:
        cache.set(CACHE_KEY, result)
        print("Result cached successfully")

    except redis.exceptions.RedisError as error:
        print(f"Redis write unavailable: {type(error).__name__}")

    return result


def main() -> None:
    cache = RedisCacheService()

    try:
        print("\n--- SCENARIO 1: REDIS AVAILABLE ---")

        cache.delete(CACHE_KEY)
        print("Answer:", get_policy(cache))

        print("\n--- SCENARIO 2: REDIS UNAVAILABLE ---")

        # Simulate an outage without stopping the real container.
        cache.client.close()
        cache.client = redis.Redis(
            host="127.0.0.1",
            port=6399,
            decode_responses=True,
            socket_connect_timeout=0.5,
            socket_timeout=0.5,
        )

        print("Answer:", get_policy(cache))

    finally:
        cache.close()


if __name__ == "__main__":
    main()
