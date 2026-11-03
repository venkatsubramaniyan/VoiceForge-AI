
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from voiceforge.cache.redis_cache import RedisCacheService


CACHE_KEY = "voiceforge:learning:stampede"
REQUEST_COUNT = 5

source_calls = 0
counter_lock = threading.Lock()

# Make all requests start their lookup together.
start_barrier = threading.Barrier(REQUEST_COUNT)


def fetch_from_source() -> str:
    global source_calls

    with counter_lock:
        source_calls += 1

    print("SOURCE RETRIEVAL")
    time.sleep(1)

    return "General insurance FAQ response"


def process_request(cache: RedisCacheService, request_id: int):
    start_barrier.wait()

    cached = cache.get(CACHE_KEY)

    if cached is not None:
        print(f"Request {request_id}: CACHE HIT")
        return cached

    print(f"Request {request_id}: CACHE MISS")

    answer = fetch_from_source()
    cache.set(CACHE_KEY, answer)

    return answer


def main():
    global source_calls

    cache = RedisCacheService()

    try:
        cache.delete(CACHE_KEY)
        source_calls = 0

        print("\n--- FIVE CONCURRENT REQUESTS ---")

        with ThreadPoolExecutor(max_workers=REQUEST_COUNT) as executor:
            futures = [
                executor.submit(process_request, cache, i)
                for i in range(1, REQUEST_COUNT + 1)
            ]

            for future in futures:
                future.result()

        print("\n--- RESULTS ---")
        print("Total customer requests:", REQUEST_COUNT)
        print("Source retrieval calls:", source_calls)

    finally:
        cache.close()


if __name__ == "__main__":
    main()
