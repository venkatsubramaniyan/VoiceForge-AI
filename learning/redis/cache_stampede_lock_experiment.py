
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from voiceforge.cache.redis_cache import RedisCacheService


CACHE_KEY = "voiceforge:learning:stampede-lock:answer"
LOCK_KEY = "voiceforge:learning:stampede-lock:lock"

REQUEST_COUNT = 5
LOCK_TTL_SECONDS = 10
WAIT_TIMEOUT_SECONDS = 5
POLL_INTERVAL_SECONDS = 0.1

start_barrier = threading.Barrier(REQUEST_COUNT)

source_calls = 0
counter_lock = threading.Lock()


# Atomically release the lock only if we still own it.
RELEASE_LOCK_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""


def fetch_from_source() -> str:
    global source_calls

    with counter_lock:
        source_calls += 1

    print("SOURCE RETRIEVAL")
    time.sleep(1)

    return "General insurance FAQ response"


def process_request(
    cache: RedisCacheService,
    request_id: int,
) -> str:
    start_barrier.wait(timeout=10)

    cached = cache.get(CACHE_KEY)

    if cached is not None:
        print(f"Request {request_id}: CACHE HIT")
        return cached

    print(f"Request {request_id}: CACHE MISS")

    token = uuid.uuid4().hex

    acquired = cache.client.set(
        LOCK_KEY,
        token,
        nx=True,
        ex=LOCK_TTL_SECONDS,
    )

    if acquired:
        print(f"Request {request_id}: LOCK ACQUIRED")

        try:
            # Double-check after obtaining the lock.
            cached = cache.get(CACHE_KEY)

            if cached is not None:
                return cached

            answer = fetch_from_source()
            cache.set(CACHE_KEY, answer)

            return answer

        finally:
            cache.client.eval(
                RELEASE_LOCK_SCRIPT,
                1,
                LOCK_KEY,
                token,
            )

    print(f"Request {request_id}: WAITING FOR CACHE")

    deadline = time.monotonic() + WAIT_TIMEOUT_SECONDS

    while time.monotonic() < deadline:
        cached = cache.get(CACHE_KEY)

        if cached is not None:
            print(f"Request {request_id}: CACHE HIT AFTER WAIT")
            return cached

        time.sleep(POLL_INTERVAL_SECONDS)

    # Learning-only fallback.
    # Production will use bounded retry and overload protection.
    print(f"Request {request_id}: WAIT TIMEOUT")
    return fetch_from_source()


def main() -> None:
    global source_calls

    cache = RedisCacheService()

    try:
        cache.delete(CACHE_KEY)
        cache.delete(LOCK_KEY)

        source_calls = 0

        print("\n--- FIVE CONCURRENT REQUESTS WITH LOCK ---")

        with ThreadPoolExecutor(
            max_workers=REQUEST_COUNT
        ) as executor:
            futures = [
                executor.submit(
                    process_request,
                    cache,
                    request_id,
                )
                for request_id in range(
                    1,
                    REQUEST_COUNT + 1,
                )
            ]

            results = [
                future.result()
                for future in futures
            ]

        print("\n--- RESULTS ---")
        print("Total requests:", len(results))
        print("Source retrieval calls:", source_calls)
        print("Unique answers:", len(set(results)))
        print("Cache populated:", cache.get(CACHE_KEY) is not None)

        assert source_calls == 1
        assert len(set(results)) == 1
        assert cache.get(CACHE_KEY) is not None

        print("STAMPede PREVENTION: PASSED")

    finally:
        cache.close()


if __name__ == "__main__":
    main()
