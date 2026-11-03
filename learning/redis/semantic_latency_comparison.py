
import time

from semantic_cache_experiment import generate_embedding
from strict_equivalence_experiment import validate_equivalence


CACHED_QUESTION = (
    "What is the waiting period for hospitalization?"
)

INCOMING_QUESTION = (
    "How long must I wait before hospitalization is covered?"
)

# Learning-only candidate score from our previous experiment.
# Actual vector search will replace this assumption later.
CANDIDATE_SIMILARITY = 0.7718
MIN_SIMILARITY = 0.70


def simulated_source_retrieval(delay_seconds: float) -> str:
    """
    Simulate source retrieval latency.

    This is not an Azure AI Search benchmark.
    """
    time.sleep(delay_seconds)
    return "Hospitalization waiting periods depend on the policy."


def run_semantic_cache_path() -> None:
    print("\n--- OPTION A: SEMANTIC CACHE ---")

    total_start = time.perf_counter()

    embedding_start = time.perf_counter()
    embedding = generate_embedding(INCOMING_QUESTION)
    embedding_latency = time.perf_counter() - embedding_start

    print("Embedding dimensions:", len(embedding))
    print(f"Embedding latency: {embedding_latency:.3f}s")

    print(f"Candidate similarity: {CANDIDATE_SIMILARITY:.4f}")
    print("Candidate is from previous evaluation (not live vector search)")

    if CANDIDATE_SIMILARITY < MIN_SIMILARITY:
        print("Candidate rejected by similarity threshold")
        return

    equivalent, reason, validation_latency = validate_equivalence(
        CACHED_QUESTION,
        INCOMING_QUESTION,
    )

    total_latency = time.perf_counter() - total_start

    print("Equivalent:", equivalent)
    print("Reason:", reason)
    print(f"LLM validation latency: {validation_latency:.3f}s")
    print(f"Total semantic path latency: {total_latency:.3f}s")
    print(
        "NOTE: Redis vector-search latency is not included."
    )


def run_source_path(delay_seconds: float) -> None:
    print(
        f"\n--- OPTION B: SIMULATED SOURCE "
        f"({delay_seconds:.1f}s) ---"
    )

    start = time.perf_counter()

    answer = simulated_source_retrieval(delay_seconds)

    latency = time.perf_counter() - start

    print("Answer:", answer)
    print(f"Total retrieval latency: {latency:.3f}s")


def main() -> None:
    run_semantic_cache_path()

    # Compare against two hypothetical retrieval durations.
    # Neither is a measurement of your Azure AI Search service.
    run_source_path(0.5)
    run_source_path(3.0)

    print("\n--- INTERPRETATION ---")
    print("Compare measured embedding + validation latency")
    print("against the two simulated source latency scenarios.")
    print("Real Azure AI Search timing is still required.")


if __name__ == "__main__":
    main()
