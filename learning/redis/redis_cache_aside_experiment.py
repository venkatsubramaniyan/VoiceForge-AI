
import time

import redis


# Connect to our local Redis server
client = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=True,
)

CACHE_KEY = "voiceforge:demo:policy:101"
CACHE_TTL = 10


def fetch_policy_from_source():
    """Simulate an expensive retrieval operation."""
    print("Fetching policy information from source...")
    time.sleep(2)
    return "Hospitalization coverage details"


def get_policy_information():
    """Implement the cache-aside pattern."""

    # Step 1: Check Redis
    cached_value = client.get(CACHE_KEY)

    if cached_value is not None:
        print("CACHE HIT")
        return cached_value

    # Step 2: Cache miss
    print("CACHE MISS")

    value = fetch_policy_from_source()

    # Step 3: Save result with expiration
    client.set(CACHE_KEY, value, ex=CACHE_TTL)

    return value


try:
    # Remove an earlier demo value for repeatable results
    client.delete(CACHE_KEY)

    print("\n--- FIRST REQUEST ---")
    start = time.perf_counter()
    result = get_policy_information()
    print("Result:", result)
    print("Time:", round(time.perf_counter() - start, 3), "seconds")

    print("\n--- SECOND REQUEST ---")
    start = time.perf_counter()
    result = get_policy_information()
    print("Result:", result)
    print("Time:", round(time.perf_counter() - start, 3), "seconds")

    print("\nRemaining TTL:", client.ttl(CACHE_KEY), "seconds")

finally:
    client.close()
