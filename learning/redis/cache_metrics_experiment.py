
import time
from dataclasses import dataclass

import redis

from voiceforge.cache.redis_cache import RedisCacheService


@dataclass
class CacheMetrics:
    hits: int = 0
    misses: int = 0
    failures: int = 0

    @property
    def total_requests(self) -> int:
        return self.hits + self.misses + self.failures

    @property
    def hit_ratio(self) -> float:
        if self.total_requests == 0:
            return 0.0

        return (self.hits / self.total_requests) * 100

    def report(self) -> None:
        print("\n--- CACHE METRICS ---")
        print("Hits:", self.hits)
        print("Misses:", self.misses)
        print("Failures:", self.failures)
        print("Total requests:", self.total_requests)
        print(f"Hit ratio: {self.hit_ratio:.1f}%")


def fetch_from_source(question: str) -> str:
    """Simulate a retrieval from Azure AI Search."""
    time.sleep(0.2)
    return f"Retrieved information for: {question}"


def get_answer(
    cache: RedisCacheService,
    question: str,
    metrics: CacheMetrics,
) -> str:
    # Fixed learning-only questions. Production keys require
    # trusted tenant, authorization, and document-version scope.
    key = f"voiceforge:learning:metrics:{question}"

    try:
        cached = cache.get(key)

        if cached is not None:
            metrics.hits += 1
            print("CACHE HIT:", question)
            return cached

        metrics.misses += 1
        print("CACHE MISS:", question)

    except redis.exceptions.RedisError:
        metrics.failures += 1
        print("CACHE UNAVAILABLE:", question)

    answer = fetch_from_source(question)

    try:
        cache.set(key, answer)
    except redis.exceptions.RedisError:
        print("Cache write skipped: Redis unavailable")

    return answer


def main() -> None:
    cache = RedisCacheService()
    metrics = CacheMetrics()

    questions = [
        "waiting_period",
        "room_rent",
        "waiting_period",
        "claim_process",
        "room_rent",
        "waiting_period",
    ]

    try:
        # Reset demo entries for predictable results.
        for question in set(questions):
            cache.delete(f"voiceforge:learning:metrics:{question}")

        for question in questions:
            get_answer(cache, question, metrics)

        metrics.report()

    finally:
        cache.close()


if __name__ == "__main__":
    main()
