
from pydantic import TypeAdapter

from voiceforge.cache.redis_cache import RedisCacheService
from voiceforge.rag.models import RetrievedEvidence


CACHE_KEY = "voiceforge:learning:rag:evidence-serialization"

# Validates a list of RetrievedEvidence objects.
evidence_adapter = TypeAdapter(list[RetrievedEvidence])


def main() -> None:
    cache = RedisCacheService()

    # Simulated Azure AI Search result.
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk_001",
            document_id="policy_101",
            document_name="health_policy.pdf",
            blob_version_id="v1",
            page_numbers=[2, 3],
            content="Hospitalization coverage is 5 lakh.",
        )
    ]

    try:
        print("\n--- STEP 1: SERIALIZE EVIDENCE ---")

        json_data = evidence_adapter.dump_json(
            evidence
        ).decode("utf-8")

        print("Serialized JSON:", json_data)

        print("\n--- STEP 2: STORE IN REDIS ---")

        cache.set(CACHE_KEY, json_data)
        print("Evidence cached successfully")

        print("\n--- STEP 3: RETRIEVE FROM REDIS ---")

        cached_json = cache.get(CACHE_KEY)

        if cached_json is None:
            raise RuntimeError("Expected cached evidence")

        restored_evidence = (
            evidence_adapter.validate_json(cached_json)
        )

        print("Restored evidence:", restored_evidence)
        print(
            "Restored type:",
            type(restored_evidence[0]).__name__,
        )

        print("\n--- STEP 4: VERIFY DATA INTEGRITY ---")

        assert restored_evidence == evidence

        print("Serialization round-trip: PASSED")

    finally:
        cache.delete(CACHE_KEY)
        cache.close()


if __name__ == "__main__":
    main()
